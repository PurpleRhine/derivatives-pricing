"""The Merton (1976) jump-diffusion model, written in the notation of the Computational Finance course.

S(t) = e^{X(t)} with X(t) = X(0) + mu t + sigma W(t) + sum_{k=1}^{N(t)} Y_k, where N is a Poisson process
with intensity lamb (jumps per year) and the jump sizes Y_k are iid N(beta, gamma^2).
With mu = r - sigma^2/2 - lamb (e^{beta + gamma^2/2} - 1) the discounted stock price is a martingale.

Why it matters: in Black-Scholes and Heston the price moves continuously, so a large fall within a few
weeks is very unlikely. Jumps make sudden crashes possible and therefore produce the steep implied
volatility skew of short-dated options.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from derivpricing.black_scholes import black_vega
from derivpricing.fourier import fft_call_prices


def cf_Merton(u, S0, T, r, sigma, lamb, beta, gamma):
    """Characteristic function chi(u) = E(e^{iuX(T)}) of the log-stock price in the Merton model."""
    mu = r - sigma**2 / 2 - lamb * (np.exp(beta + 0.5 * gamma**2) - 1)
    return np.exp(1j * u * (np.log(S0) + mu * T) - 0.5 * sigma**2 * u**2 * T
                  + lamb * T * (np.exp(1j * u * beta - 0.5 * gamma**2 * u**2) - 1))


def call_Merton(F, K, T, D, sigma, lamb, beta, gamma):
    """Discounted Merton call prices for an array of strikes K (one Carr-Madan FFT).

    The model is written on the forward: S0 = F and r = 0 inside the characteristic function,
    so that E(S(T)) = F; the price is then discounted with D.
    """
    cf = lambda u: cf_Merton(u, F, T, 0.0, sigma, lamb, beta, gamma)
    return D * fft_call_prices(cf, np.atleast_1d(K))


def prices_Merton(params, surface: pd.DataFrame) -> np.ndarray:
    """Merton prices of all options in an implied-vol surface (puts via put-call parity)."""
    sigma, lamb, beta, gamma = params
    prices = np.zeros(len(surface))
    for _, g in surface.groupby("expiry", sort=False):
        F, D, T = g["F"].iloc[0], g["D"].iloc[0], g["T"].iloc[0]
        K = g["strike"].to_numpy()
        calls = call_Merton(F, K, T, D, sigma, lamb, beta, gamma)
        puts = calls - D * (F - K)                                   # put-call parity
        prices[surface.index.get_indexer(g.index)] = np.where(g["type"] == "call", calls, puts)
    return prices


def calibrate_Merton(surface: pd.DataFrame, init=(0.12, 1.0, -0.1, 0.1)):
    """Calibrate (sigma, lamb, beta, gamma) by least squares on vega-weighted price errors.

    Dividing a price error by the Black vega turns it into an (approximate) implied-vol error,
    exactly as in the Heston calibration.
    """
    surface = surface.reset_index(drop=True)
    vega = black_vega(surface["F"], surface["strike"], surface["T"], surface["iv"], surface["D"]).to_numpy()
    market = surface["price"].to_numpy()

    def residuals(params):
        return (prices_Merton(params, surface) - market) / np.maximum(vega, 1e-3)

    lower = [0.01, 0.01, -1.0, 0.01]     # sigma, lamb, beta, gamma
    upper = [1.0, 20.0, 0.5, 1.0]
    result = least_squares(residuals, init, bounds=(lower, upper))
    return result.x


# ------------------------------------------------------------------------------------------
# Bates (1996): Heston stochastic volatility + Merton jumps
# ------------------------------------------------------------------------------------------


def cf_Bates(u, F, T, heston, lamb, beta, gamma):
    """Characteristic function of log S(T) in the Bates model, written on the forward F.

    Stochastic volatility and jumps are independent, so the characteristic function is the
    Heston one times the jump part of Merton (compensated so that E(S(T)) = F):
        chi(u) = chi_Heston(u) * exp( lamb T (e^{iu beta - gamma^2 u^2 / 2} - 1)
                                     - iu lamb T (e^{beta + gamma^2 / 2} - 1) )
    """
    from derivpricing.heston import heston_charfn

    jump = (lamb * T * (np.exp(1j * u * beta - 0.5 * gamma**2 * u**2) - 1)
            - 1j * u * lamb * T * (np.exp(beta + 0.5 * gamma**2) - 1))
    return heston_charfn(heston, F, T)(u) * np.exp(jump)


def prices_Bates(params, surface: pd.DataFrame) -> np.ndarray:
    """Bates prices of all options in a surface. params = (v0, kappa, theta, sigma, rho, lamb, beta, gamma)."""
    from derivpricing.heston import HestonParams

    heston = HestonParams(*params[:5])
    lamb, beta, gamma = params[5:]
    prices = np.zeros(len(surface))
    for _, g in surface.groupby("expiry", sort=False):
        F, D, T = g["F"].iloc[0], g["D"].iloc[0], g["T"].iloc[0]
        K = g["strike"].to_numpy()
        calls = D * fft_call_prices(lambda u: cf_Bates(u, F, T, heston, lamb, beta, gamma), K)
        prices[surface.index.get_indexer(g.index)] = np.where(g["type"] == "call", calls, calls - D * (F - K))
    return prices


def calibrate_Bates(surface: pd.DataFrame, init):
    """Calibrate the 8 Bates parameters (vega-weighted least squares, as for Heston and Merton)."""
    surface = surface.reset_index(drop=True)
    vega = black_vega(surface["F"], surface["strike"], surface["T"], surface["iv"], surface["D"]).to_numpy()
    market = surface["price"].to_numpy()

    def residuals(params):
        return (prices_Bates(params, surface) - market) / np.maximum(vega, 1e-3)

    lower = [1e-4, 0.05, 1e-4, 0.05, -0.99, 0.0, -1.0, 0.01]
    upper = [1.0, 15.0, 1.0, 3.0, 0.5, 20.0, 0.5, 1.0]
    return least_squares(residuals, np.clip(init, lower, upper), bounds=(lower, upper)).x
