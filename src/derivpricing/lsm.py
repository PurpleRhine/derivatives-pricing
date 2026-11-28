"""American options by least-squares Monte Carlo (Longstaff & Schwartz, 2001).

At each exercise date, going backwards, the continuation value is estimated by regressing the
discounted future cash flows of in-the-money paths on basis functions of the current stock
price. A path exercises if the immediate payoff exceeds the estimated continuation value.
The resulting estimate is (slightly) low-biased because the regression gives a sub-optimal
exercise rule.
"""

import numpy as np

from derivpricing.monte_carlo import MCResult, gbm_paths


def lsm_american_put(S, K, T, r, sigma, n_paths=100_000, n_steps=50, degree=3, seed=0) -> MCResult:
    """American put price by Longstaff-Schwartz with polynomial basis in S/K."""
    paths = gbm_paths(S, T, r, sigma, n_paths, n_steps, seed, antithetic=True)
    dt = T / n_steps
    disc = np.exp(-r * dt)

    cashflow = np.maximum(K - paths[:, -1], 0.0)       # value if held to maturity
    for t in range(n_steps - 2, -1, -1):
        cashflow *= disc                                # discount one step back to time t
        st = paths[:, t]
        exercise = np.maximum(K - st, 0.0)
        itm = exercise > 0
        if itm.sum() <= degree + 1:
            continue
        x = st[itm] / K                                 # scaling keeps the regression well conditioned
        basis = np.vander(x, degree + 1)
        coef, *_ = np.linalg.lstsq(basis, cashflow[itm], rcond=None)
        continuation = basis @ coef
        ex_now = exercise[itm] > continuation
        idx = np.where(itm)[0][ex_now]
        cashflow[idx] = exercise[idx]
    cashflow *= disc                                    # from the first exercise date to time 0
    price = max(float(cashflow.mean()), K - S)          # immediate exercise at time 0
    return MCResult(price, float(cashflow.std(ddof=1) / np.sqrt(cashflow.size)))
