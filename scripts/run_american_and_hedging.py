"""American options and delta hedging.

Part 1: American put priced with a binomial tree, Crank-Nicolson (with projection) and
        Longstaff-Schwartz Monte Carlo, plus the early-exercise boundary.
Part 2: Delta-hedging P&L in simulation (rebalancing frequency, wrong volatility) and on real
        S&P 500 data: selling one-month at-the-money calls at the VIX implied volatility and
        delta-hedging them daily, 1998-2026.

Run from the project root:
    python scripts/run_american_and_hedging.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from derivpricing.binomial import crr_exercise_boundary, crr_price
from derivpricing.black_scholes import bs_greeks, bs_price
from derivpricing.hedging import gbm_paths_with_start, hedge_short_call
from derivpricing.lsm import lsm_american_put
from derivpricing.pde import crank_nicolson
from derivpricing.plotting import plot_american, plot_hedging

ROOT = Path(__file__).resolve().parents[1]
K, T, R, SIGMA = 100.0, 1.0, 0.06, 0.20


def american() -> pd.DataFrame:
    rows = []
    for S in [80.0, 90.0, 100.0, 110.0, 120.0]:
        lsm = lsm_american_put(S, K, T, R, SIGMA, n_paths=200_000, n_steps=50)
        rows.append({
            "S": S,
            "European (BS)": float(bs_price(S, K, T, R, SIGMA, call=False)),
            "American (CRR)": crr_price(S, K, T, R, SIGMA, 5000, call=False, american=True),
            "American (Crank-Nicolson)": crank_nicolson(S, K, T, R, SIGMA, 800, 800, call=False, american=True),
            "American (LSM)": lsm.price,
            "LSM std. error": lsm.std_error,
        })
    df = pd.DataFrame(rows)
    df["Early-exercise premium"] = df["American (CRR)"] - df["European (BS)"]
    return df


def simulated_hedging() -> tuple[dict, pd.DataFrame]:
    """3-month ATM call, realised vol 20%, hedged daily, weekly or monthly; and with wrong vols."""
    S0, k, t, r = 100.0, 100.0, 0.25, 0.03
    paths = gbm_paths_with_start(S0, t, r, 0.20, 50_000, 63, seed=7)
    sims = {
        "Daily hedge": hedge_short_call(paths, k, t, r, 0.20, 0.20, 1),
        "Weekly hedge": hedge_short_call(paths, k, t, r, 0.20, 0.20, 5),
        "Monthly hedge": hedge_short_call(paths, k, t, r, 0.20, 0.20, 21),
    }
    rows = []
    premium = float(bs_price(S0, k, t, r, 0.20))
    for label, pnl in sims.items():
        rows.append({"Case": label, "Mean P&L": pnl.mean(), "Std. P&L": pnl.std(),
                     "Std. in % of premium": 100 * pnl.std() / premium})
    for implied in (0.15, 0.25):
        pnl = hedge_short_call(paths, k, t, r, implied, implied, 1)
        rows.append({"Case": f"Daily hedge, sold and hedged at {implied:.0%} implied vol (realised 20%)",
                     "Mean P&L": pnl.mean(), "Std. P&L": pnl.std(),
                     "Std. in % of premium": 100 * pnl.std() / premium})
    return sims, pd.DataFrame(rows)


def real_hedging() -> pd.DataFrame:
    """Sell a 1-month ATM SPX call at the VIX each month, delta-hedge daily at that implied vol."""
    import yfinance as yf

    raw = yf.download(["^GSPC", "^VIX", "^IRX"], start="1998-01-01", auto_adjust=True, progress=False)["Close"]
    data = raw.dropna()
    S, vix, irx = data["^GSPC"].to_numpy(), (data["^VIX"] / 100).to_numpy(), (data["^IRX"] / 100).to_numpy()
    rows = []
    n = 21
    for start in range(0, len(S) - n, n):
        path = S[start:start + n + 1][None, :]
        sig, r = vix[start], irx[start]
        pnl = hedge_short_call(path, path[0, 0], n / 252, r, sig, sig, 1)[0]
        realised = np.std(np.diff(np.log(path[0])), ddof=1) * np.sqrt(252)
        rows.append({"date": data.index[start + n], "pnl_bp": 1e4 * pnl / path[0, 0],
                     "implied": sig, "realised": realised})
    return pd.DataFrame(rows).set_index("date")


def main() -> None:
    am = american()
    t_b, s_b = crr_exercise_boundary(100.0, K, T, R, SIGMA, n_steps=2000)
    sims, sim_table = simulated_hedging()
    real = real_hedging()

    real_stats = {
        "Months": len(real),
        "Mean P&L (bp of notional)": f"{real['pnl_bp'].mean():.1f}",
        "Median P&L (bp)": f"{real['pnl_bp'].median():.1f}",
        "Share of profitable months": f"{100 * (real['pnl_bp'] > 0).mean():.0f} %",
        "Worst month (bp)": f"{real['pnl_bp'].min():.0f} ({real['pnl_bp'].idxmin():%b %Y})",
        "Average implied vol (VIX)": f"{100 * real['implied'].mean():.1f} %",
        "Average realised vol": f"{100 * real['realised'].mean():.1f} %",
    }
    md = ["## American put (K = 100, T = 1, r = 6 %, sigma = 20 %)\n",
          am.to_markdown(index=False, floatfmt=".4f"),
          "\n## Simulated delta hedging of a short 3-month ATM call (S = K = 100, premium "
          f"{float(bs_price(100, 100, 0.25, 0.03, 0.2)):.2f})\n",
          sim_table.to_markdown(index=False, floatfmt=".3f"),
          "\n## Real data: short 1-month ATM S&P 500 call at VIX implied vol, delta-hedged daily\n",
          pd.Series(real_stats).to_frame("Value").to_markdown(floatfmt=".1f")]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "american_and_hedging.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    plot_american((t_b, s_b), am, K, ROOT / "figures" / "american_put.png")
    plot_hedging(sims, real, ROOT / "figures" / "delta_hedging.png")


if __name__ == "__main__":
    main()
