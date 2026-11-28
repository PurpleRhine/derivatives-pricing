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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from derivpricing.binomial import crr_exercise_boundary, crr_price
from derivpricing.black_scholes import bs_greeks, bs_price, implied_vol
from derivpricing.hedging import gbm_paths_with_start, hedge_short_call
from derivpricing.heston import HestonParams, call_Heston_paths, simulate_Heston, to_course_notation
from derivpricing.lsm import lsm_american_put
from derivpricing.pde import call_BS_FiDi_CN, crank_nicolson
from derivpricing.plotting import plot_american, plot_hedging, set_style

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
    price_and_gamma_surface()
    hedging_in_heston_world()


# ======================================================================================
# Price and gamma surface of a European call from the Crank-Nicolson scheme (as in Notebook 06)
# ======================================================================================
def price_and_gamma_surface():
    r = 0.03
    sigma = 0.2
    K = 100
    T = 0.25                                    # 3-month call, as in the hedging simulation
    a, b = -1.0, 0.7                            # log-moneyness range of the grid
    m = 600
    nu_max = 600
    t, S, v_S = call_BS_FiDi_CN(r, sigma, a, b, m, nu_max, T, K)

    # Gamma = second derivative of the price with respect to S (finite differences on the grid)
    gamma_S = np.gradient(np.gradient(v_S, S, axis=1), S, axis=1)

    keep_S = (S >= 70) & (S <= 130)
    keep_t = t <= T - 2 / 252                   # stop two trading days before expiry (gamma -> infinity)
    S_grid, t_grid = np.meshgrid(S[keep_S], t[keep_t])
    fig = plt.figure(figsize=(13, 5.5))
    for n, (Z, label) in enumerate([(v_S, "Call price V(t, S)"), (gamma_S, "Gamma d2V / dS2")]):
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        ax.plot_surface(t_grid, S_grid, Z[np.ix_(keep_t, keep_S)], cmap=plt.cm.coolwarm,
                        rstride=8, cstride=8, edgecolor="grey", linewidth=0.15)
        ax.set_xlabel("t (years)")
        ax.set_ylabel("Stock price S")
        ax.set_zlabel(label)
        ax.view_init(elev=25, azim=-130)
        ax.set_title(label)
    fig.suptitle("European call (K = 100, T = 3 months) from the Crank-Nicolson scheme",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "cn_price_gamma_surface.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: the price surface (left) bends into the payoff max(S - K, 0) as t approaches
    # expiry. Gamma (right) is small and spread out far from expiry, but becomes a sharp spike at the
    # strike shortly before expiry. Gamma is exactly what a discrete delta hedge cannot capture
    # between two rebalancing dates, so the hedging error is concentrated at-the-money near expiry.


# ======================================================================================
# Hedging when the world is Heston: Black-Scholes delta vs. Heston delta
# ======================================================================================
def hedging_in_heston_world():
    # Typical equity parameters (Heston notation; course notation via to_course_notation)
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)
    c = to_course_notation(p)
    S0, K, T, r = 100.0, 100.0, 0.25, 0.03
    N, m = 2000, 63                                  # paths, daily hedges over 3 months
    dt = T / m
    S, gamma = simulate_Heston(S0, T, r, c["gam0"], c["kappa"], c["lamb"], c["sig_tilde"], c["rho"], N, m, seed=20)

    premium, _ = call_Heston_paths(S0, K, T, r, 0.0, p.v0, p, n_u=1500)      # sold at the Heston price
    sigma_imp = implied_vol(float(premium[0]), S0 * np.exp(r * T), K, T, np.exp(-r * T))

    def delta(strategy, i):
        """Hedge ratio of every path at time t_i."""
        tau = T - i * dt
        if strategy == "Black-Scholes delta, implied vol at inception":
            return bs_greeks(S[:, i], K, tau, r, sigma_imp)["delta"]
        if strategy == "Black-Scholes delta, current volatility sqrt(gamma_t)":
            return bs_greeks(S[:, i], K, tau, r, np.sqrt(np.maximum(gamma[:, i], 1e-6)))["delta"]
        price, d = call_Heston_paths(S[:, i], K, tau, r, 0.0, gamma[:, i], p, n_u=1500)
        if strategy == "Heston delta":
            return d
        # Minimum-variance delta: also hedges the part of the volatility move that is correlated
        # with the stock (rho < 0: volatility rises when the stock falls)
        h = 1e-4
        price_up, _ = call_Heston_paths(S[:, i], K, tau, r, 0.0, gamma[:, i] + h, p, n_u=1500)
        dC_dv = (price_up - price) / h
        return d + p.rho * p.sigma / S[:, i] * dC_dv

    strategies = ["Black-Scholes delta, implied vol at inception",
                  "Black-Scholes delta, current volatility sqrt(gamma_t)",
                  "Heston delta",
                  "Heston minimum-variance delta"]
    pnl = {}
    for strategy in strategies:
        cash = premium[0] - delta(strategy, 0) * S[:, 0]
        shares = delta(strategy, 0)
        for i in range(1, m):
            cash = cash * np.exp(r * dt)
            new_shares = delta(strategy, i)
            cash = cash - (new_shares - shares) * S[:, i]          # rebalance once per day
            shares = new_shares
        cash = cash * np.exp(r * dt)
        pnl[strategy] = cash + shares * S[:, -1] - np.maximum(S[:, -1] - K, 0)

    table = pd.DataFrame({k: {"Mean P&L": v.mean(), "Std. P&L": v.std(),
                              "5% quantile": np.quantile(v, 0.05)} for k, v in pnl.items()}).T
    md = ["\n## Hedging in a Heston world (short 3-month ATM call, premium "
          f"{premium[0]:.2f}, {N} paths, daily rebalancing)\n",
          f"Heston: v0 = {p.v0}, kappa = {p.kappa}, theta = {p.theta}, sigma = {p.sigma}, rho = {p.rho}; "
          f"implied vol at inception {100 * sigma_imp:.2f} %.\n",
          table.to_markdown(floatfmt=".3f")]
    with open(ROOT / "results" / "american_and_hedging.md", "a", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    set_style()
    colors = ["#9e9e9e", "#8d6e63", "#e08a1e", "#1f5f99"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    y = np.arange(len(strategies))
    ax1.barh(y, [pnl[k].std() for k in strategies], color=colors)
    for i, k in enumerate(strategies):
        ax1.text(pnl[k].std() + 0.02, i, f"{pnl[k].std():.2f}", va="center")
    ax1.set_yticks(y, [k.replace(", ", ",\n") for k in strategies], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Standard deviation of the hedging P&L")
    ax1.set_title("Hedging error by strategy")
    ax1.grid(axis="y", visible=False)
    for k, color in zip(strategies, colors):
        ax2.ecdf(pnl[k], color=color, lw=1.8, label=k)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlim(-4, 3)
    ax2.set_xlabel("Hedging P&L at expiry (option on a stock worth 100)")
    ax2.set_ylabel("Share of paths with P&L below x")
    ax2.set_title("Distribution of the hedging P&L (left tail = large losses)")
    ax2.legend(fontsize=8, loc="upper left")
    fig.suptitle("The world is Heston: which delta hedges a short call best?", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "hedging_heston_world.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: in a stochastic-volatility world a stock-only hedge cannot remove the
    # volatility risk, so no strategy reaches zero. The minimum-variance delta does best: with
    # rho < 0 a falling stock comes with rising volatility, which makes the call more valuable, so
    # the hedge should hold fewer shares. Surprisingly, the "correct" Heston delta (derivative at
    # fixed variance) hedges worst: it ignores exactly this correlation. The Black-Scholes delta
    # at the implied vol lies in between - which is why practitioners adjust it for the skew
    # (Hull & White, 2017).


if __name__ == "__main__":
    main()
