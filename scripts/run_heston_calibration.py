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

import numpy as np
import pandas as pd
from scipy.stats import norm

from derivpricing.calibration import breeden_litzenberger, calibrate_heston, market_density, model_implied_vols
from derivpricing.heston import heston_call_prices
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


if __name__ == "__main__":
    main()
