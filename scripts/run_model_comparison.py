"""Which model explains the S&P 500 surface, and how much does the model matter for exotics?

Part 1: five models calibrated to the same 4,777 SPX options
        (Black-Scholes with one volatility, Black-Scholes with one volatility per expiry,
        Heston, Merton jump-diffusion, Bates = Heston + jumps).
Part 2: model risk. The calibrated models price the same vanilla options almost identically,
        but what do they say about barrier, Asian and crash-protection options?

Run from the project root:
    python scripts/run_model_comparison.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from derivpricing.black_scholes import black_price, black_vega, implied_vol
from derivpricing.calibration import calibrate_heston, robust_smile_fit
from derivpricing.heston import HestonParams, simulate_Heston, to_course_notation
from derivpricing.market_data import load_latest_surface
from derivpricing.merton import calibrate_Bates, calibrate_Merton, prices_Bates, prices_Merton
from derivpricing.calibration import _model_prices as prices_Heston
from derivpricing.plotting import set_style

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"Black-Scholes (one vol)": "#9e9e9e", "Black-Scholes (vol per expiry)": "#8d6e63",
          "Heston": "#e08a1e", "Merton": "#26a69a", "Bates": "#1f5f99"}


def implied_vols(prices, surface):
    return np.array([implied_vol(p, F, K, T, D, call=(typ == "call")) for p, F, K, T, D, typ
                     in zip(prices, surface["F"], surface["strike"], surface["T"], surface["D"], surface["type"])])


def black_prices(sigma, surface):
    calls = black_price(surface["F"], surface["strike"], surface["T"], sigma, surface["D"], call=True)
    puts = black_price(surface["F"], surface["strike"], surface["T"], sigma, surface["D"], call=False)
    return np.where(surface["type"] == "call", calls, puts)


# ======================================================================================
# Part 1: calibrate five models to the same surface
# ======================================================================================
def calibrate_all(surface):
    vega = black_vega(surface["F"], surface["strike"], surface["T"], surface["iv"], surface["D"]).to_numpy()
    market = surface["price"].to_numpy()

    # Black-Scholes with ONE volatility for all options
    obj = lambda s: np.sum(((black_prices(s, surface) - market) / vega) ** 2)
    sigma_flat = minimize_scalar(obj, bounds=(0.05, 0.6), method="bounded").x

    # Black-Scholes with one volatility PER EXPIRY (a different model for every maturity)
    sigma_exp = np.zeros(len(surface))
    for _, g in surface.groupby("expiry"):
        idx = g.index.to_numpy()
        obj = lambda s: np.sum(((black_prices(s, surface.loc[idx]) - market[idx]) / vega[idx]) ** 2)
        sigma_exp[idx] = minimize_scalar(obj, bounds=(0.05, 0.8), method="bounded").x

    heston, _ = calibrate_heston(surface)
    merton = calibrate_Merton(surface)
    bates = calibrate_Bates(surface, np.r_[heston.as_array(), merton[1:]])

    model_iv = {
        "Black-Scholes (one vol)": np.full(len(surface), sigma_flat),
        "Black-Scholes (vol per expiry)": sigma_exp,
        "Heston": implied_vols(prices_Heston(heston, surface), surface),
        "Merton": implied_vols(prices_Merton(merton, surface), surface),
        "Bates": implied_vols(prices_Bates(bates, surface), surface),
    }
    params = {"sigma_flat": sigma_flat, "heston": heston, "merton": merton, "bates": bates}
    return model_iv, params


def error_table(surface, model_iv):
    # Smoothed market smile per expiry: separates model error from quote noise
    iv_smooth = np.zeros(len(surface))
    for _, g in surface.groupby("expiry"):
        x = np.log(g["strike"] / g["F"]).to_numpy()
        iv_smooth[g.index] = robust_smile_fit(x, g["iv"].to_numpy())(x)
    days = surface["T"] * 365.25
    buckets = pd.cut(days, [0, 60, 180, 365, 1000], labels=["1-2 months", "2-6 months", "6-12 months", "1-2.5 years"])
    rows = []
    for name, iv in model_iv.items():
        err = 100 * (iv - iv_smooth)
        row = {"Model": name, "Parameters": {"Black-Scholes (one vol)": "1",
                                             "Black-Scholes (vol per expiry)": str(surface["expiry"].nunique()),
                                             "Heston": "5", "Merton": "4", "Bates": "8"}[name]}
        for b in buckets.cat.categories:
            row[b] = np.sqrt(np.nanmean(err[buckets == b] ** 2))
        row["All"] = np.sqrt(np.nanmean(err**2))
        row["All (vs. raw quotes)"] = np.sqrt(np.nanmean((100 * (iv - surface["iv"])) ** 2))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_part1(surface, model_iv, table):
    # Figure 1: error by maturity bucket
    buckets = ["1-2 months", "2-6 months", "6-12 months", "1-2.5 years"]
    x = np.arange(len(buckets))
    width = 0.16
    plt.figure(figsize=(10, 4.6))
    for i, (_, row) in enumerate(table.iterrows()):
        plt.bar(x + (i - 2) * width, row[buckets].astype(float), width, color=COLORS[row["Model"]],
                label=f"{row['Model']} ({row['Parameters']} par.)")
    plt.xticks(x, buckets)
    plt.ylabel("RMSE vs. smoothed market smile (vol pts)")
    plt.title("How well does each model fit the S&P 500 surface?")
    plt.grid(alpha=0.5, axis="y")
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "model_comparison_rmse.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: one volatility for everything (grey) is far off at every maturity - this is
    # the failure of Black-Scholes. A separate volatility per expiry fixes the term structure but
    # not the skew. Heston, Merton and Bates produce a skew from a single set of parameters and
    # are several times more accurate; the remaining differences between them are small.

    # Figure 2: smiles of three maturities with all models
    expiries = surface.groupby("expiry")["T"].first()
    chosen = [(expiries - d / 365.25).abs().idxmin() for d in (35, 180, 540)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, expiry in zip(axes, chosen):
        g = surface[surface["expiry"] == expiry]
        k = (g["strike"] / g["F"]).to_numpy()
        order = np.argsort(k)
        ax.scatter(k, 100 * g["iv"], s=8, color="#cfd6dd", label="Market quotes")
        for name, iv in model_iv.items():
            ax.plot(k[order], 100 * iv[g.index][order], lw=1.8, color=COLORS[name], label=name)
        ax.set_title(f"{expiry} ({g['T'].iloc[0] * 365.25:.0f} days)")
        ax.set_xlabel("Moneyness K / F")
        ax.grid(alpha=0.5)
    axes[0].set_ylabel("Implied volatility (%)")
    axes[0].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "model_comparison_smiles.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: Black-Scholes draws horizontal lines - it cannot produce a smile at all.
    # The three advanced models bend into the skew; at 35 days the market skew is steepest and
    # all models stay slightly too flat in the far wings.


# ======================================================================================
# Part 2: model risk for exotic options
# ======================================================================================
def jump_factor(N, m, T, lamb, beta, gamma, seed):
    """Cumulative jump factor exp(sum of jumps up to t_i) for N paths on m steps (Merton jumps)."""
    rng = np.random.default_rng(seed=seed)
    dt = T / m
    n_jumps = rng.poisson(lamb * dt, size=(N, m))
    jumps = beta * n_jumps + gamma * np.sqrt(n_jumps) * rng.normal(size=(N, m))
    return np.hstack([np.ones((N, 1)), np.exp(np.cumsum(jumps, axis=1))])


def simulate_models(params, S0, T, r_drift, N, m):
    """Price paths (N, m + 1) of all four models with the same random numbers where possible."""
    rng = np.random.default_rng(seed=20)
    dt = T / m
    paths = {}

    # Black-Scholes: exact GBM with the at-the-money volatility of this maturity
    sigma = params["sigma_atm"]
    Z = rng.normal(size=(N, m))
    logS = np.cumsum((r_drift - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * Z, axis=1)
    paths["Black-Scholes (ATM vol)"] = S0 * np.hstack([np.ones((N, 1)), np.exp(logS)])

    # Heston: exact variance simulation (course notation)
    c = to_course_notation(params["heston"])
    S_h, _ = simulate_Heston(S0, T, r_drift, c["gam0"], c["kappa"], c["lamb"], c["sig_tilde"], c["rho"], N, m, seed=20)
    paths["Heston"] = S_h

    # Merton: GBM with drift reduced by the jump compensator, times the jump factor
    sigma_m, lamb, beta, gamma = params["merton"]
    k = np.exp(beta + gamma**2 / 2) - 1
    logS = np.cumsum((r_drift - lamb * k - sigma_m**2 / 2) * dt + sigma_m * np.sqrt(dt) * Z, axis=1)
    paths["Merton"] = S0 * np.hstack([np.ones((N, 1)), np.exp(logS)]) * jump_factor(N, m, T, lamb, beta, gamma, 21)

    # Bates: Heston with compensated drift, times the jump factor
    hb = HestonParams(*params["bates"][:5])
    lamb_b, beta_b, gamma_b = params["bates"][5:]
    k_b = np.exp(beta_b + gamma_b**2 / 2) - 1
    cb = to_course_notation(hb)
    S_b, _ = simulate_Heston(S0, T, r_drift - lamb_b * k_b, cb["gam0"], cb["kappa"], cb["lamb"],
                             cb["sig_tilde"], cb["rho"], N, m, seed=20)
    paths["Bates"] = S_b * jump_factor(N, m, T, lamb_b, beta_b, gamma_b, 22)
    return paths


def exotic_prices(paths, S0, D):
    """Discounted Monte Carlo prices of five products (daily monitoring)."""
    rows = {}
    for name, S in paths.items():
        S_T = S[:, -1]
        rows[name] = {
            "Vanilla ATM call": D * np.mean(np.maximum(S_T - S0, 0)),
            "Down-and-out call (barrier 85%)": D * np.mean(np.maximum(S_T - S0, 0) * (S.min(axis=1) > 0.85 * S0)),
            "Up-and-out call (barrier 120%)": D * np.mean(np.maximum(S_T - S0, 0) * (S.max(axis=1) < 1.20 * S0)),
            "Down-and-in put (barrier 80%)": D * np.mean(np.maximum(S0 - S_T, 0) * (S.min(axis=1) <= 0.80 * S0)),
            "Asian call (daily average)": D * np.mean(np.maximum(S[:, 1:].mean(axis=1) - S0, 0)),
        }
    return pd.DataFrame(rows)


def plot_part2(table):
    relative = table.div(table["Heston"], axis=0) * 100
    x = np.arange(len(table))
    width = 0.2
    colors = {"Black-Scholes (ATM vol)": "#9e9e9e", "Heston": "#e08a1e", "Merton": "#26a69a", "Bates": "#1f5f99"}
    plt.figure(figsize=(11, 4.8))
    for i, model in enumerate(table.columns):
        plt.bar(x + (i - 1.5) * width, relative[model], width, color=colors[model], label=model)
    plt.axhline(100, color="black", lw=0.8)
    plt.xticks(x, table.index, rotation=12)
    plt.ylabel("Price relative to Heston (%)")
    plt.title("Same vanilla prices, different exotic prices: model risk")
    plt.grid(alpha=0.5, axis="y")
    plt.ylim(0, 125)
    plt.legend(loc="upper center", ncols=4, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "exotic_model_risk.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: all models are calibrated to (or, for Black-Scholes, take the volatility from)
    # the same option market and agree on the vanilla call. For path-dependent products they
    # disagree substantially: the barrier and crash-protection prices depend on how volatility and
    # jumps move along the path - information that vanilla prices do not pin down.


def main():
    set_style()                                 # common look of all figures in the project
    surface, chain, valuation, rate = load_latest_surface()
    print(f"{len(surface)} options, {surface['expiry'].nunique()} expiries, valuation {valuation:%Y-%m-%d}")

    model_iv, params = calibrate_all(surface)
    table1 = error_table(surface, model_iv)
    plot_part1(surface, model_iv, table1)

    # Part 2: one-year exotics on the expiry closest to one year
    expiries = surface.groupby("expiry")["T"].first()
    e1y = (expiries - 1.0).abs().idxmin()
    g = surface[surface["expiry"] == e1y]
    F, D, T = g["F"].iloc[0], g["D"].iloc[0], g["T"].iloc[0]
    S0 = chain["spot"].iloc[0]
    r_drift = np.log(F / S0) / T                                    # risk-neutral drift r - q
    params["sigma_atm"] = float(np.interp(F, g["strike"], g["iv"]))
    paths = simulate_models(params, S0, T, r_drift, N=100_000, m=252)
    table2 = exotic_prices(paths, S0, D)
    plot_part2(table2)

    h, m_, b = params["heston"], params["merton"], params["bates"]
    md = ["## Part 1: five models calibrated to the same SPX surface\n",
          f"{len(surface)} options, {surface['expiry'].nunique()} expiries, {valuation:%Y-%m-%d}. "
          "RMSE in vol points against the smoothed market smile (last column: against raw quotes).\n",
          table1.to_markdown(index=False, floatfmt=".2f"),
          f"\nBlack-Scholes one vol: {100 * params['sigma_flat']:.1f} %. "
          f"Merton: sigma = {m_[0]:.3f}, lamb = {m_[1]:.2f}, beta = {m_[2]:.3f}, gamma = {m_[3]:.3f}. "
          f"Bates: v0 = {b[0]:.4f}, kappa = {b[1]:.2f}, theta = {b[2]:.4f}, sigma = {b[3]:.2f}, rho = {b[4]:.2f}, "
          f"lamb = {b[5]:.2f}, beta = {b[6]:.3f}, gamma = {b[7]:.3f}.",
          f"\n## Part 2: exotic options, maturity {e1y} ({T:.2f} years), strike = spot {S0:,.0f}\n",
          "Monte Carlo with 100,000 paths and daily monitoring; Black-Scholes uses the ATM implied vol "
          f"of this expiry ({100 * params['sigma_atm']:.1f} %).\n",
          table2.to_markdown(floatfmt=",.1f"),
          "\nRelative to Heston (%):\n",
          (table2.div(table2["Heston"], axis=0) * 100).to_markdown(floatfmt=".0f")]
    (ROOT / "results" / "model_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
