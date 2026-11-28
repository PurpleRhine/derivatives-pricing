"""Black-Scholes / Black-76 closed-form prices, Greeks and implied volatility.

All formulas are written on the forward F = S e^{(r-q)T} with discount factor D = e^{-rT}
(Black-76). This form is model-agnostic about dividends and is what we observe in the market:
from put-call parity we can read off F and D directly from option prices.

    call = D (F N(d1) - K N(d2)),  put = D (K N(-d2) - F N(-d1)),
    d1 = (ln(F/K) + sigma^2 T / 2) / (sigma sqrt(T)),  d2 = d1 - sigma sqrt(T)
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def forward_from_spot(S, T, r, q=0.0):
    """Forward price F = S e^{(r - q) T}."""
    return S * np.exp((r - q) * T)


def black_price(F, K, T, sigma, D=1.0, call=True):
    """Black-76 price of a European call or put on the forward F (works on arrays)."""
    F, K, T, sigma = (np.asarray(x, float) for x in (F, K, T, sigma))
    vol = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * vol**2) / vol
        d2 = d1 - vol
        if call:
            price = D * (F * norm.cdf(d1) - K * norm.cdf(d2))
            intrinsic = D * np.maximum(F - K, 0.0)
        else:
            price = D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
            intrinsic = D * np.maximum(K - F, 0.0)
    return np.where(vol > 0, price, intrinsic)


def bs_price(S, K, T, r, sigma, q=0.0, call=True):
    """Black-Scholes price on the spot (convenience wrapper around black_price)."""
    return black_price(forward_from_spot(S, T, r, q), K, T, sigma, np.exp(-r * T), call)


def bs_greeks(S, K, T, r, sigma, q=0.0, call=True) -> dict:
    """Delta, Gamma, Vega (per 1.00 vol) and Theta (per year) on the spot."""
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf = norm.pdf(d1)
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    gamma = disc_q * pdf / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf * sqrt_t
    if call:
        delta = disc_q * norm.cdf(d1)
        theta = -S * disc_q * pdf * sigma / (2 * sqrt_t) - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = -S * disc_q * pdf * sigma / (2 * sqrt_t) + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def black_vega(F, K, T, sigma, D=1.0):
    """Vega of the Black-76 price (identical for calls and puts)."""
    vol = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * vol**2) / vol
    return D * F * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, F, K, T, D=1.0, call=True, lo=1e-4, hi=5.0) -> float:
    """Implied Black volatility by Brent root finding. Returns NaN if no solution exists.

    A solution exists only if the price lies between the no-arbitrage bounds
    (intrinsic value and the upper bound D*F for calls, D*K for puts).
    """
    lower = D * max(F - K, 0.0) if call else D * max(K - F, 0.0)
    upper = D * F if call else D * K
    if not (lower < price < upper):
        return np.nan

    def f(sig):
        return float(black_price(F, K, T, sig, D, call)) - price

    if f(lo) * f(hi) > 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-10)
