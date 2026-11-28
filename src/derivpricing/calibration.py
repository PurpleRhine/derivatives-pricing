"""Heston calibration to an implied-volatility surface and risk-neutral densities.

Calibration objective: vega-weighted price errors,

    min_theta  sum_i ( (C_model_i(theta) - C_mkt_i) / vega_i )^2

Dividing a price error by the Black vega converts it to (approximately) an implied-vol error,
so every option counts in vol points - without inverting the model price for every option in
every iteration. Model prices for all strikes of one expiry come from a single Carr-Madan FFT.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from derivpricing.black_scholes import black_price, black_vega, implied_vol
from derivpricing.heston import HestonParams, heston_call_prices

BOUNDS = (np.array([1e-4, 0.05, 1e-4, 0.05, -0.99]), np.array([1.0, 15.0, 1.0, 3.0, 0.5]))


def _model_prices(p: HestonParams, surface: pd.DataFrame) -> np.ndarray:
    """Heston prices of all options in the surface (calls and puts via put-call parity)."""
    out = np.empty(len(surface))
    for _, g in surface.groupby("expiry", sort=False):
        F, D, T = g["F"].iloc[0], g["D"].iloc[0], g["T"].iloc[0]
        calls = heston_call_prices(p, F, T, g["strike"].to_numpy(), D)
        prices = np.where(g["type"] == "call", calls, calls - D * (F - g["strike"].to_numpy()))
        out[surface.index.get_indexer(g.index)] = prices
    return out


def calibrate_heston(surface: pd.DataFrame, x0: HestonParams | None = None) -> tuple[HestonParams, dict]:
    """Calibrate the five Heston parameters to an implied-vol surface.

    surface: DataFrame with columns expiry, type, strike, price, T, F, D, iv (from market_data).
    Returns the parameters and a dict with fit statistics.
    """
    surface = surface.reset_index(drop=True)
    vega = black_vega(surface["F"], surface["strike"], surface["T"], surface["iv"], surface["D"]).to_numpy()
    market = surface["price"].to_numpy()
    if x0 is None:
        atm = surface.loc[(surface["strike"] / surface["F"] - 1).abs().idxmin(), "iv"]
        x0 = HestonParams(v0=atm**2, kappa=2.0, theta=atm**2, sigma=0.8, rho=-0.7)

    def residuals(x):
        return (_model_prices(HestonParams(*x), surface) - market) / np.maximum(vega, 1e-3)

    res = least_squares(residuals, x0.as_array(), bounds=BOUNDS, method="trf", x_scale="jac")
    p = HestonParams(*res.x)
    model_iv = model_implied_vols(p, surface)
    err = 100 * (model_iv - surface["iv"].to_numpy())
    stats = {"rmse_vol_pts": float(np.sqrt(np.nanmean(err**2))),
             "mae_vol_pts": float(np.nanmean(np.abs(err))),
             "n_options": int(len(surface)), "feller": p.feller, "success": bool(res.success)}
    return p, stats


def model_implied_vols(p: HestonParams, surface: pd.DataFrame) -> np.ndarray:
    """Black implied vols of the Heston prices for every option of the surface."""
    surface = surface.reset_index(drop=True)
    prices = _model_prices(p, surface)
    return np.array([implied_vol(pr, F, K, T, D, call=(t == "call"))
                     for pr, F, K, T, D, t in zip(prices, surface["F"], surface["strike"],
                                                  surface["T"], surface["D"], surface["type"])])


def breeden_litzenberger(strikes: np.ndarray, call_prices: np.ndarray, D: float) -> tuple[np.ndarray, np.ndarray]:
    """Risk-neutral density q(K) = 1/D * d^2 C / dK^2 by central finite differences.

    Requires an equidistant strike grid. Returns (inner strikes, density).
    """
    h = strikes[1] - strikes[0]
    second = (call_prices[2:] - 2 * call_prices[1:-1] + call_prices[:-2]) / h**2
    return strikes[1:-1], second / D


def robust_smile_fit(x: np.ndarray, iv: np.ndarray, degree: int = 4, iterations: int = 5) -> np.poly1d:
    """Smooth smile: polynomial in log-moneyness x, fitted with iteratively reweighted least squares.

    Quotes that deviate by more than ~2 robust standard deviations (stale prices) get a
    smaller weight in each iteration (Huber weights), so they cannot bend the smile.
    """
    w = np.ones_like(iv)
    for _ in range(iterations):
        coef = np.polyfit(x, iv, degree, w=w)
        resid = iv - np.polyval(coef, x)
        scale = 1.4826 * np.median(np.abs(resid)) + 1e-6       # robust std (MAD)
        w = np.minimum(1.0, 2.0 * scale / np.maximum(np.abs(resid), 1e-12))
    return np.poly1d(coef)


def market_density(smile: pd.DataFrame, F: float, D: float, T: float, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Risk-neutral density implied by one market smile.

    Raw option prices are far too noisy for a second derivative, so the smile is first smoothed
    (robust polynomial in log-moneyness), then Black prices are computed on a fine equidistant
    strike grid, then Breeden-Litzenberger is applied.
    """
    x = np.log(smile["strike"].to_numpy() / F)
    fit = robust_smile_fit(x, smile["iv"].to_numpy())
    strikes = np.linspace(smile["strike"].min(), smile["strike"].max(), n)
    calls = black_price(F, strikes, T, fit(np.log(strikes / F)), D, call=True)
    return breeden_litzenberger(strikes, calls, D)
