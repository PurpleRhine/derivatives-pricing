"""Delta hedging in discrete time.

A trader sells a call, receives the premium and holds Delta shares, rebalanced at discrete
dates and financed at the risk-free rate. In the Black-Scholes world with continuous hedging the
final P&L would be exactly zero. In practice it is not:

* discrete rebalancing leaves gamma risk between hedge dates: the P&L standard deviation falls
  roughly with the square root of the number of hedges (Derman & Kani);
* if the option is sold at an implied volatility different from the realised volatility, the
  hedged position earns approximately  1/2 * Gamma * S^2 * (sigma_implied^2 - sigma_realised^2) dt
  per period - the economic basis of volatility trading.
"""

import numpy as np

from derivpricing.black_scholes import bs_greeks, bs_price


def hedge_short_call(paths: np.ndarray, K: float, T: float, r: float, sigma_hedge: float,
                     premium_vol: float, hedge_every: int = 1) -> np.ndarray:
    """Final P&L of a short call that is delta-hedged on given price paths.

    paths        : array (n_paths, n_steps + 1) including S_0 in column 0
    sigma_hedge  : volatility used to compute the hedge ratio
    premium_vol  : implied volatility at which the call is sold
    hedge_every  : rebalance every `hedge_every` time steps (1 = every step)
    Returns the P&L at expiry for every path (positive = profit for the option seller).
    """
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1
    dt = T / n_steps
    S0 = paths[:, 0]
    cash = bs_price(S0, K, T, r, premium_vol)                 # premium received
    delta = bs_greeks(S0, K, T, r, sigma_hedge)["delta"]
    cash = cash - delta * S0                                  # buy delta shares
    for i in range(1, n_steps + 1):
        cash = cash * np.exp(r * dt)                          # interest on the cash account
        S = paths[:, i]
        tau = T - i * dt
        if i < n_steps and i % hedge_every == 0:
            new_delta = bs_greeks(S, K, tau, r, sigma_hedge)["delta"]
            cash -= (new_delta - delta) * S                   # rebalance
            delta = new_delta
    S_T = paths[:, -1]
    return cash + delta * S_T - np.maximum(S_T - K, 0.0)


def gbm_paths_with_start(S0, T, r, sigma, n_paths, n_steps, seed=0) -> np.ndarray:
    """GBM paths including S_0 in the first column."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_paths = np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    return S0 * np.hstack([np.ones((n_paths, 1)), np.exp(log_paths)])
