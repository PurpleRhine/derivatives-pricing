"""Calibrate the Heston model to the S&P 500 implied-volatility surface.

Uses the most recent option-chain snapshot in data/ (or downloads one), extracts forwards from
put-call parity, computes implied vols of out-of-the-money options, calibrates Heston and
extracts the risk-neutral density with Breeden-Litzenberger.

Run from the project root:
    python scripts/run_heston_calibration.py            # latest snapshot in data/
    python scripts/run_heston_calibration.py --download # fresh snapshot first
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from derivpricing.black_scholes import implied_vol
from derivpricing.calibration import (
    breeden_litzenberger, calibrate_heston, market_density, model_implied_vols, robust_smile_fit,
)
from derivpricing.heston import heston_call_prices, simulate_Heston, to_simulation_notation
from derivpricing.merton import calibrate_Merton, prices_Merton
from derivpricing.market_data import (
    DATA_DIR, build_surface, clean_chain, download_spx_chain, implied_forwards, load_chain,
)
from derivpricing.plotting import plot_density, plot_error_heatmap, plot_smiles

ROOT = Path(__file__).resolve().parents[1]


def latest_rate() -> float:
    """13-week T-bill yield (Yahoo ^IRX) as the risk-free rate."""
    import yfinance as yf

    irx = yf.download("^IRX", period="10d", progress=False, auto_adjust=True)["Close"].squeeze().dropna()
    return float(irx.iloc[-1]) / 100


def main() -> None:
    snapshots = sorted(DATA_DIR.glob("spx_chain_*.csv"))
    if "--download" in sys.argv or not snapshots:
        download_spx_chain()
        snapshots = sorted(DATA_DIR.glob("spx_chain_*.csv"))
    chain = load_chain(snapshots[-1])
    # Valuation time: the last trade in the snapshot (correct on weekends, when quotes are zero)
    valuation = pd.to_datetime(chain["lastTradeDate"]).dt.tz_localize(None).max()
    rate = latest_rate()

    df = clean_chain(chain, valuation)
    fwd = implied_forwards(df, rate=rate)
    surface = build_surface(df, fwd, moneyness=(0.75, 1.25), min_T=30 / 365, max_T=2.5)
    counts = surface.groupby("expiry").size()
    surface = surface[surface["expiry"].isin(counts[counts >= 15].index)].reset_index(drop=True)

    params, stats = calibrate_heston(surface)
    model_iv = model_implied_vols(params, surface)
    print(f"Snapshot {snapshots[-1].name}, valuation {valuation:%Y-%m-%d %H:%M}, rate {rate:.4f}")
    print(params, stats)

    # ---- results table --------------------------------------------------------------
    by_exp = (surface.assign(err=100 * (model_iv - surface["iv"].to_numpy()))
              .groupby("expiry").agg(days=("T", lambda t: round(t.iloc[0] * 365.25)),
                                     options=("iv", "size"),
                                     rmse=("err", lambda e: np.sqrt(np.nanmean(e**2)))))
    p = params
    md = [f"Snapshot: SPX options, {valuation:%Y-%m-%d} (spot {chain['spot'].iloc[0]:,.1f}), "
          f"risk-free rate {100 * rate:.2f} %, {stats['n_options']} out-of-the-money options, "
          f"{surface['expiry'].nunique()} expiries\n",
          "| Parameter | Value | Meaning |", "|:--|--:|:--|",
          f"| v0 | {p.v0:.4f} | spot variance (vol {100 * np.sqrt(p.v0):.1f} %) |",
          f"| theta | {p.theta:.4f} | long-run variance (vol {100 * np.sqrt(p.theta):.1f} %) |",
          f"| kappa | {p.kappa:.2f} | mean-reversion speed (half-life {np.log(2) / p.kappa * 12:.1f} months) |",
          f"| sigma | {p.sigma:.2f} | volatility of variance |",
          f"| rho | {p.rho:.2f} | correlation of price and variance |",
          f"\nFit: RMSE {stats['rmse_vol_pts']:.2f} vol pts, mean absolute error {stats['mae_vol_pts']:.2f} "
          f"vol pts. Feller condition 2*kappa*theta > sigma^2: {'satisfied' if p.feller else 'violated'}.\n",
          by_exp.rename(columns={"days": "Days", "options": "Options", "rmse": "RMSE (vol pts)"})
          .to_markdown(floatfmt=".2f")]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "heston_calibration.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # ---- figures --------------------------------------------------------------------
    expiries = list(by_exp.index)
    targets = [35, 60, 95, 180, 365, 730]
    chosen = []
    for d in targets:
        e = (by_exp["days"] - d).abs().idxmin()
        if e not in chosen:
            chosen.append(e)
    plot_smiles(surface, model_iv, chosen,
                f"S&P 500 implied volatility smiles vs. calibrated Heston model ({valuation:%d %b %Y})",
                ROOT / "figures" / "heston_smiles.png")
    plot_error_heatmap(surface, model_iv, ROOT / "figures" / "heston_error_heatmap.png")

    # Risk-neutral density for the expiry closest to three months
    e3m = expiries[int(np.argmin(np.abs(by_exp["days"].to_numpy() - 91)))]
    g = surface[surface["expiry"] == e3m]
    F, D, T = g["F"].iloc[0], g["D"].iloc[0], g["T"].iloc[0]
    k_mkt, q_mkt = market_density(g, F, D, T)
    grid = np.linspace(g["strike"].min(), g["strike"].max(), 400)
    k_h, q_h = breeden_litzenberger(grid, heston_call_prices(params, F, T, grid, D), D)
    atm_iv = float(np.interp(F, g["strike"], g["iv"]))
    s = atm_iv * np.sqrt(T)
    lognormal = norm.pdf((np.log(k_mkt / F) + 0.5 * s**2) / s) / (k_mkt * s)
    plot_density({"Market (Breeden-Litzenberger)": (k_mkt, q_mkt), "Heston": (k_h, q_h),
                  f"Lognormal (Black-Scholes, ATM vol {100 * atm_iv:.1f} %)": (k_mkt, lognormal)},
                 F, f"Risk-neutral density of the S&P 500 on {e3m}",
                 ROOT / "figures" / "risk_neutral_density.png")

    volatility_surface_3d(surface, params, valuation)
    heston_sample_paths(params, chain["spot"].iloc[0], rate)
    merton_vs_heston(surface, params, by_exp)


# ======================================================================================
# Step 2: the implied volatility surface in 3D (market vs. Heston)
# ======================================================================================
def volatility_surface_3d(surface, params, valuation):
    k_grid = np.linspace(0.85, 1.15, 31)                    # moneyness K / F
    expiries = surface.groupby("expiry")["T"].first().sort_values()
    T_grid = expiries.to_numpy()
    iv_market = np.zeros((len(T_grid), len(k_grid)))
    iv_heston = np.zeros((len(T_grid), len(k_grid)))
    for j, expiry in enumerate(expiries.index):
        g = surface[surface["expiry"] == expiry]
        F, D, T = g["F"].iloc[0], g["D"].iloc[0], g["T"].iloc[0]
        # Market: robust smile fit per expiry (removes stale quotes), only inside the quoted range
        smile = robust_smile_fit(np.log(g["strike"] / F).to_numpy(), g["iv"].to_numpy())
        k_min, k_max = (g["strike"] / F).min(), (g["strike"] / F).max()
        iv_market[j] = np.where((k_grid >= k_min) & (k_grid <= k_max), smile(np.log(k_grid)), np.nan)
        # Heston: model prices on the same strikes, converted back into implied vols
        calls = heston_call_prices(params, F, T, k_grid * F, D)
        iv_heston[j] = [implied_vol(c, F, k * F, T, D, call=True) for c, k in zip(calls, k_grid)]

    k_mesh, T_mesh = np.meshgrid(k_grid, T_grid)
    fig = plt.figure(figsize=(13, 5.5))
    for n, (iv, title) in enumerate([(iv_market, "Market (SPX, smoothed per expiry)"),
                                     (iv_heston, "Calibrated Heston model")]):
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        ax.plot_surface(k_mesh, T_mesh, 100 * iv, cmap=plt.cm.coolwarm, vmin=10, vmax=35,
                        edgecolor="grey", linewidth=0.15)
        ax.set_xlabel("Moneyness K / F")
        ax.set_ylabel("Maturity T (years)")
        ax.set_zlabel("Implied volatility (%)")
        ax.set_zlim(8, 40)
        ax.view_init(elev=24, azim=-55)       # short maturities and low strikes in front
        ax.set_title(title)
    fig.suptitle(f"S&P 500 implied volatility surface, {valuation:%d %b %Y}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "vol_surface_3d.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: implied volatility is not one number (as Black-Scholes assumes) but a surface.
    # Along the moneyness axis it falls from low strikes to high strikes (skew: protection against
    # crashes is expensive); along the maturity axis the skew flattens. Heston reproduces both
    # features with only five parameters; its surface is smoother than the market's, especially
    # for the shortest maturities where the market skew is steepest.


# ======================================================================================
# Step 3: what does the calibrated Heston model look like? Sample paths
# ======================================================================================
def heston_sample_paths(params, S0, r):
    c = to_simulation_notation(params)
    gam0, kappa, lamb, sig_tilde, rho = c["gam0"], c["kappa"], c["lamb"], c["sig_tilde"], c["rho"]
    T = 1
    m = 252
    N = 5
    S, gamma = simulate_Heston(S0, T, r, gam0, kappa, lamb, sig_tilde, rho, N, m, seed=20)
    t_grid = np.linspace(0, T, m + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for i in range(N):
        ax1.plot(t_grid, S[i], lw=1.2)
        ax2.plot(t_grid, 100 * np.sqrt(gamma[i]), lw=1.2)
    ax1.set_ylabel("Index level S(t)")
    ax1.grid(alpha=0.5)
    ax1.set_title("Five simulated paths of the calibrated Heston model (one colour = one path)")
    ax2.axhline(100 * np.sqrt(kappa / lamb), color="black", lw=1, ls="--",
                label="Long-run volatility sqrt(kappa / lamb)")
    ax2.set_ylabel("Volatility sqrt(gamma(t)) (%)")
    ax2.set_xlabel("t (years)")
    ax2.grid(alpha=0.5)
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "heston_paths.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: with rho close to -0.8, the volatility (bottom) jumps up exactly when the index
    # (top) falls - the leverage effect that creates the skew. The fast mean reversion (lamb > 7,
    # half-life about one month) pulls volatility back to its long-run level within weeks, and the
    # very high vol of vol makes volatility spike and collapse; because the Feller condition is
    # violated, the variance repeatedly comes close to zero.


# ======================================================================================
# Step 4: jumps vs. stochastic volatility for short maturities (Merton vs. Heston)
# ======================================================================================
def merton_vs_heston(surface, params, by_exp):
    short = surface[surface["T"] <= 70 / 365].reset_index(drop=True)     # 1-2 month options
    sigma, lamb, beta, gamma = calibrate_Merton(short)
    params_short, _ = calibrate_heston(short)

    iv_merton = np.array([implied_vol(p, F, K, T, D, call=(typ == "call")) for p, F, K, T, D, typ
                          in zip(prices_Merton((sigma, lamb, beta, gamma), short), short["F"],
                                 short["strike"], short["T"], short["D"], short["type"])])
    iv_heston_all = model_implied_vols(params, short)
    iv_heston_short = model_implied_vols(params_short, short)

    # Errors against the quotes and against the smoothed market smile (removes stale-quote noise)
    iv_smooth = np.zeros(len(short))
    for expiry, g in short.groupby("expiry"):
        F = g["F"].iloc[0]
        smile = robust_smile_fit(np.log(g["strike"] / F).to_numpy(), g["iv"].to_numpy())
        iv_smooth[g.index] = smile(np.log(g["strike"] / F).to_numpy())
    rows = []
    for name, iv in [("Heston, calibrated to all maturities", iv_heston_all),
                     ("Heston, calibrated to 1-2 months only", iv_heston_short),
                     ("Merton jump-diffusion, 1-2 months only", iv_merton)]:
        rows.append({"Model": name,
                     "RMSE vs. quotes (vol pts)": np.sqrt(np.nanmean((100 * (iv - short["iv"])) ** 2)),
                     "RMSE vs. smoothed smile (vol pts)": np.sqrt(np.nanmean((100 * (iv - iv_smooth)) ** 2))})
    table = pd.DataFrame(rows)
    p_s = params_short
    md = ["## Short maturities: Merton jump-diffusion vs. Heston\n",
          f"{len(short)} options with 1-2 months to expiry ({short['expiry'].nunique()} expiries).\n",
          table.to_markdown(index=False, floatfmt=".2f"),
          f"\nMerton parameters: sigma = {sigma:.3f}, lamb = {lamb:.2f} jumps per year, "
          f"beta = {beta:.3f} (mean jump {100 * (np.exp(beta + gamma**2 / 2) - 1):.1f} %), gamma = {gamma:.3f}.",
          f"\nHeston (1-2 months only): v0 = {p_s.v0:.4f}, kappa = {p_s.kappa:.2f}, theta = {p_s.theta:.4f}, "
          f"sigma = {p_s.sigma:.2f}, rho = {p_s.rho:.2f}."]
    with open(ROOT / "results" / "heston_calibration.md", "a", encoding="utf-8") as f:
        f.write("\n" + "\n".join(md) + "\n")
    print("\n".join(md))

    # Plot the smile of the expiry closest to 35 days
    expiry = short.groupby("expiry")["T"].first().sub(35 / 365.25).abs().idxmin()
    g = short[short["expiry"] == expiry]
    k = (g["strike"] / g["F"]).to_numpy()
    order = np.argsort(k)
    plt.figure(figsize=(9, 5))
    plt.scatter(k, 100 * g["iv"], s=10, color="#9aa5b1", label="Market quotes (SPX)")
    plt.plot(k[order], 100 * iv_heston_all[g.index][order], lw=2, label="Heston (all maturities)")
    plt.plot(k[order], 100 * iv_heston_short[g.index][order], lw=2, ls="--", label="Heston (1-2 months only)")
    plt.plot(k[order], 100 * iv_merton[g.index][order], lw=2, label="Merton jump-diffusion (1-2 months only)")
    plt.xlabel("Moneyness K / F")
    plt.ylabel("Implied volatility (%)")
    plt.title(f"Short-dated smile ({expiry}, {g['T'].iloc[0] * 365.25:.0f} days): jumps vs. stochastic volatility")
    plt.grid(alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "merton_vs_heston_short.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: see the table above. Both models reach a similar error against the quotes,
    # which is dominated by stale weekend prices. The interesting difference is in the parameters:
    # Merton explains the steep short-dated skew with a handful of crash-like jumps per year, while
    # Heston needs extreme values (mean reversion at its upper bound, very high vol of vol).


if __name__ == "__main__":
    main()
