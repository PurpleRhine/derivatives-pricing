"""Monte Carlo pricing under Black-Scholes with variance reduction.

Every estimator returns an `MCResult` with the estimate and its standard error, so the
efficiency of variance-reduction techniques can be compared at the same number of paths.

Techniques
----------
* antithetic variates  : use Z and -Z, average the two payoffs
* control variates     : subtract beta * (Y - E[Y]) with a correlated Y of known mean
* importance sampling  : sample Z from N(theta, 1) and re-weight, for rare payoffs
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class MCResult:
    price: float
    std_error: float

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def _result(samples: np.ndarray) -> MCResult:
    return MCResult(float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(samples.size)))


def _terminal(S, T, r, sigma, z, q=0.0):
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


# ------------------------------------------------------------------------------------------
# European call
# ------------------------------------------------------------------------------------------


def mc_european_call(S, K, T, r, sigma, n_paths, method="plain", seed=0, q=0.0) -> MCResult:
    """European call by Monte Carlo.

    method = "plain"       : standard estimator
             "antithetic"  : n_paths / 2 pairs (Z, -Z), same total number of payoff evaluations
             "control"     : control variate Y = discounted S_T with known mean S e^{-qT}
             "both"        : antithetic pairs plus control variate
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    if method in ("antithetic", "both"):
        z = rng.standard_normal(n_paths // 2)
        payoff = 0.5 * disc * (np.maximum(_terminal(S, T, r, sigma, z, q) - K, 0)
                               + np.maximum(_terminal(S, T, r, sigma, -z, q) - K, 0))
        control = 0.5 * disc * (_terminal(S, T, r, sigma, z, q) + _terminal(S, T, r, sigma, -z, q))
    else:
        z = rng.standard_normal(n_paths)
        payoff = disc * np.maximum(_terminal(S, T, r, sigma, z, q) - K, 0)
        control = disc * _terminal(S, T, r, sigma, z, q)

    if method in ("control", "both"):
        # Optimal beta = Cov(X, Y) / Var(Y), estimated from the same sample
        beta = np.cov(payoff, control)[0, 1] / np.var(control, ddof=1)
        payoff = payoff - beta * (control - S * np.exp(-q * T))
    return _result(payoff)


def mc_call_importance_sampling(S, K, T, r, sigma, n_paths, seed=0) -> tuple[MCResult, MCResult]:
    """Deep out-of-the-money call: plain MC vs. importance sampling with a mean shift.

    Under the shifted measure Z ~ N(theta, 1) with theta chosen so that the shifted median of
    S_T equals the strike. Likelihood ratio: exp(-theta Z + theta^2 / 2).
    Returns (plain result, importance-sampling result).
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    z = rng.standard_normal(n_paths)
    plain = disc * np.maximum(_terminal(S, T, r, sigma, z) - K, 0)

    theta = (np.log(K / S) - (r - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    y = z + theta
    weight = np.exp(-theta * y + 0.5 * theta**2)
    shifted = disc * np.maximum(_terminal(S, T, r, sigma, y) - K, 0) * weight
    return _result(plain), _result(shifted)


# ------------------------------------------------------------------------------------------
# Path-dependent options
# ------------------------------------------------------------------------------------------


def gbm_paths(S, T, r, sigma, n_paths, n_steps, seed=0, antithetic=False) -> np.ndarray:
    """Exact GBM paths on an equidistant grid, shape (n_paths, n_steps) without S_0."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    n_draw = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal((n_draw, n_steps))
    if antithetic:
        z = np.vstack([z, -z])
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return S * np.exp(np.cumsum(increments, axis=1))


def geometric_asian_call(S, K, T, r, sigma, n_steps) -> float:
    """Closed-form price of a discretely monitored geometric-average Asian call."""
    n = n_steps
    mean = np.log(S) + (r - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    var = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    d1 = (mean - np.log(K) + var) / np.sqrt(var)
    d2 = d1 - np.sqrt(var)
    return float(np.exp(-r * T) * (np.exp(mean + 0.5 * var) * norm.cdf(d1) - K * norm.cdf(d2)))


def mc_asian_call(S, K, T, r, sigma, n_paths, n_steps=50, method="plain", seed=0) -> MCResult:
    """Arithmetic-average Asian call; method "control" uses the geometric Asian as control variate.

    The geometric and the arithmetic average are almost perfectly correlated, and the geometric
    Asian has a closed-form price - a textbook control variate (Kemna & Vorst, 1990).
    """
    paths = gbm_paths(S, T, r, sigma, n_paths, n_steps, seed)
    disc = np.exp(-r * T)
    arith = disc * np.maximum(paths.mean(axis=1) - K, 0)
    if method == "plain":
        return _result(arith)
    geo = disc * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0)
    beta = np.cov(arith, geo)[0, 1] / np.var(geo, ddof=1)
    return _result(arith - beta * (geo - geometric_asian_call(S, K, T, r, sigma, n_steps)))


def down_and_out_call_closed_form(S, K, B, T, r, sigma) -> float:
    """Continuously monitored down-and-out call (B < K, no rebate), Merton (1973) / Reiner-Rubinstein."""
    from derivpricing.black_scholes import bs_price

    lam = (r + 0.5 * sigma**2) / sigma**2
    vanilla_reflected = float(bs_price(B**2 / S, K, T, r, sigma))
    return float(bs_price(S, K, T, r, sigma)) - (B / S) ** (2 * lam - 2) * vanilla_reflected


def mc_down_and_out_call(S, K, B, T, r, sigma, n_paths, n_steps=252, seed=0,
                         bridge_correction=True) -> MCResult:
    """Down-and-out call by Monte Carlo on a discrete grid.

    Discrete monitoring misses barrier crossings between grid points, which biases the price
    upwards. With bridge_correction=True, the probability that the Brownian bridge between two
    grid points crossed the barrier, exp(-2 ln(S_i/B) ln(S_{i+1}/B) / (sigma^2 dt)), is used
    to kill paths - this removes the discretisation bias.
    """
    paths = gbm_paths(S, T, r, sigma, n_paths, n_steps, seed)
    full = np.hstack([np.full((n_paths, 1), S), paths])
    alive = (full > B).all(axis=1)
    if bridge_correction:
        dt = T / n_steps
        a, b = np.log(full[:, :-1] / B), np.log(full[:, 1:] / B)
        p_cross = np.exp(-2 * np.clip(a, 0, None) * np.clip(b, 0, None) / (sigma**2 * dt))
        survive = np.prod(1 - p_cross, axis=1)
    else:
        survive = 1.0
    payoff = np.exp(-r * T) * np.maximum(paths[:, -1] - K, 0) * alive * survive
    return _result(payoff)
