"""Shared plot style and all figures of the project."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#1f5f99", "#e08a1e", "#26a69a", "#7e57c2", "#c62828", "#8d6e63", "#42a5f5", "#9e9e9e"]
GREY = "#9aa5b1"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=PALETTE),
    })


def save(fig: plt.Figure, path: Path | None) -> plt.Figure:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ------------------------------------------------------------------------------------------
# Numerical methods
# ------------------------------------------------------------------------------------------


def plot_accuracy_vs_runtime(bench: pd.DataFrame, path: Path | None = None) -> plt.Figure:
    """bench: columns method, runtime_s, error. One line per method, log-log."""
    set_style()
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (method, g) in enumerate(bench.groupby("method", sort=False)):
        g = g.sort_values("runtime_s")
        ax.plot(g["runtime_s"], g["error"], marker="o", ms=5, lw=1.6, color=PALETTE[i % len(PALETTE)],
                label=method)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Runtime per price, seconds (log scale)")
    ax.set_ylabel("Absolute pricing error (log scale)")
    ax.set_title("Accuracy vs. speed: one European call, six numerical methods")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax.text(0.99, 0.98, "Monte Carlo error = standard error of the estimate\n"
            "Reference: Black-Scholes closed form", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="#555")
    fig.tight_layout()
    return save(fig, path)


def plot_variance_reduction(table: pd.DataFrame, running: dict, path: Path | None = None) -> plt.Figure:
    """Left: variance reduction factors (log scale). Right: running MC estimate, plain vs. control variate."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    labels = table["case"]
    y = np.arange(len(table))
    ax1.barh(y, table["variance_reduction"], color=PALETTE[0])
    for i, v in enumerate(table["variance_reduction"]):
        ax1.text(v * 1.08, i, f"{v:,.1f}x" if v < 10 else f"{v:,.0f}x", va="center", fontsize=9)
    ax1.set_xscale("log")
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Variance reduction factor (log scale)")
    ax1.set_title("Same number of paths, much less noise")
    ax1.grid(axis="y", visible=False)
    ax1.set_xlim(1, table["variance_reduction"].max() * 8)

    n = running["n"]
    for key, color in (("plain", GREY), ("control", PALETTE[1])):
        est, se = running[key]
        ax2.plot(n, est, color=color, lw=1.4, label=f"{'Plain' if key == 'plain' else 'Control variate'} Monte Carlo")
        ax2.fill_between(n, est - 1.96 * se, est + 1.96 * se, color=color, alpha=0.2, lw=0)
    ax2.axhline(running["reference"], color="black", lw=0.8, ls="--", label="Reference price")
    ax2.set_xscale("log")
    ax2.set_xlabel("Number of paths (log scale)")
    ax2.set_ylabel("Price estimate with 95% band")
    ax2.set_title("Arithmetic Asian call: geometric Asian as control variate")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    return save(fig, path)


def plot_american(boundary: tuple[np.ndarray, np.ndarray], table: pd.DataFrame, K: float,
                  path: Path | None = None) -> plt.Figure:
    """Left: early-exercise boundary of an American put. Right: early-exercise premium by moneyness."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    t, b = boundary
    ax1.plot(t, b, color=PALETTE[0], lw=2, label="Exercise boundary S*(t)")
    ax1.fill_between(t, 0, b, color=PALETTE[4], alpha=0.12, label="Exercise immediately")
    ax1.axhline(K, color="black", lw=0.8, ls="--", label="Strike")
    ax1.set_ylim(b.min() * 0.9, K * 1.05)
    ax1.set_xlabel("Time, years")
    ax1.set_ylabel("Stock price")
    ax1.set_title("American put: when should you exercise?")
    ax1.legend(loc="lower right")

    x = np.arange(len(table))
    w = 0.38
    ax2.bar(x - w / 2, table["European (BS)"], w, color=GREY, label="European (Black-Scholes)")
    ax2.bar(x + w / 2, table["American (CRR)"], w, color=PALETTE[0], label="American (binomial, 5,000 steps)")
    ax2.errorbar(x + w / 2, table["American (LSM)"], yerr=1.96 * table["LSM std. error"], fmt="o",
                 color=PALETTE[1], ms=4, capsize=3, label="American (Longstaff-Schwartz, 95% CI)")
    ax2.set_xticks(x, [f"S = {s:g}" for s in table["S"]])
    ax2.set_ylabel("Put price")
    ax2.set_title("Early-exercise premium is largest in the money")
    ax2.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return save(fig, path)


# ------------------------------------------------------------------------------------------
# Market: Heston calibration and risk-neutral density
# ------------------------------------------------------------------------------------------


def plot_smiles(surface: pd.DataFrame, model_iv: np.ndarray, expiries: list, title: str,
                path: Path | None = None) -> plt.Figure:
    """Market implied-vol smiles (dots) and Heston smiles (lines) for selected expiries."""
    set_style()
    n = len(expiries)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.4 * rows), sharey=True)
    surface = surface.reset_index(drop=True).assign(model_iv=model_iv)
    for ax, expiry in zip(axes.flat, expiries):
        g = surface[surface["expiry"] == expiry]
        k = g["strike"] / g["F"]
        ax.scatter(k, 100 * g["iv"], s=9, color=GREY, label="Market (SPX)")
        ax.plot(k, 100 * g["model_iv"], color=PALETTE[1], lw=2, label="Heston fit")
        days = g["T"].iloc[0] * 365.25
        err = 100 * np.sqrt(np.nanmean((g["model_iv"] - g["iv"]) ** 2))
        ax.set_title(f"{expiry}  ({days:.0f} days)   RMSE {err:.1f} vol pts", fontsize=10)
        ax.set_xlabel("Moneyness K / F")
    for ax in axes.flat[n:]:
        ax.axis("off")
    for row in axes.reshape(rows, cols):
        row[0].set_ylabel("Implied volatility, %")
    axes.flat[0].legend(loc="upper right")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_error_heatmap(surface: pd.DataFrame, model_iv: np.ndarray, path: Path | None = None) -> plt.Figure:
    """Heston minus market implied vol, binned by moneyness and maturity."""
    set_style()
    df = surface.reset_index(drop=True).assign(err=100 * (model_iv - surface["iv"].to_numpy()))
    df["k_bin"] = pd.cut(df["strike"] / df["F"], np.arange(0.75, 1.2501, 0.05))
    df["T_bin"] = pd.cut(df["T"] * 12, [0, 1, 2, 3, 6, 9, 12, 18, 30],
                         labels=["<1m", "1-2m", "2-3m", "3-6m", "6-9m", "9-12m", "12-18m", "18-30m"])
    grid = df.pivot_table(index="T_bin", columns="k_bin", values="err", aggfunc="mean", observed=False)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    lim = np.nanmax(np.abs(grid.to_numpy()))
    im = ax.imshow(grid.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [f"{iv.mid:.2f}" for iv in grid.columns], rotation=0)
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set_xlabel("Moneyness K / F (bin centre)")
    ax.set_ylabel("Maturity")
    ax.grid(False)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Heston - market, vol pts")
    ax.set_title("Where Heston misses: short-dated wings and the long end of the term structure")
    fig.tight_layout()
    return save(fig, path)


def plot_density(curves: dict, F: float, title: str, path: Path | None = None) -> plt.Figure:
    """Risk-neutral densities: {label: (strikes, density)} on a common axis of moneyness."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, (label, (k, q)) in enumerate(curves.items()):
        for ax in (ax1, ax2):
            ax.plot(k / F, q * F, lw=2, color=[PALETTE[0], PALETTE[1], GREY][i % 3], label=label)
    ax1.set_title(title)
    ax1.set_xlabel("S_T / F")
    ax1.set_ylabel("Density (per unit of S_T / F)")
    ax1.legend(loc="upper left")
    ax2.set_yscale("log")
    ax2.set_xlim(right=1.0)
    ax2.set_ylim(bottom=1e-2)
    ax2.set_title("Left tail, log scale")
    ax2.set_xlabel("S_T / F")
    fig.tight_layout()
    return save(fig, path)


# ------------------------------------------------------------------------------------------
# Hedging
# ------------------------------------------------------------------------------------------


def plot_hedging(sim: dict, real: pd.DataFrame, path: Path | None = None) -> plt.Figure:
    """Left: simulated hedging P&L by rebalancing frequency. Right: real SPX short-call P&L."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.linspace(-6, 6, 81)
    for i, (label, pnl) in enumerate(sim.items()):
        ax1.hist(pnl, bins=bins, histtype="step", lw=1.8, color=PALETTE[i],
                 label=f"{label}: std {pnl.std():.2f}", density=True)
    ax1.set_xlabel("Hedging P&L at expiry (option on a stock worth 100)")
    ax1.set_ylabel("Density")
    ax1.set_title("Delta hedging is never perfect in discrete time")
    ax1.legend(loc="upper left", fontsize=9)

    cum = real["pnl_bp"].cumsum()
    ax2.plot(real.index, cum, color=PALETTE[0], lw=1.5)
    ax2.set_ylabel("Cumulative P&L, basis points of notional")
    ax2.set_title("Selling delta-hedged 1-month SPX calls at VIX implied vol")
    # Label the worst months, at most one label per 12 months so labels do not overlap
    labelled = []
    for d, v in real["pnl_bp"].sort_values().items():
        if len(labelled) == 3:
            break
        if all(abs((d - other).days) > 365 for other in labelled):
            labelled.append(d)
            ax2.annotate(f"{d:%b %Y}: {v:.0f} bp", (d, cum.loc[d]), xytext=(0, -18),
                         textcoords="offset points", ha="center", fontsize=8, color=PALETTE[4],
                         arrowprops={"arrowstyle": "-", "color": PALETTE[4], "lw": 0.8})
    ax2.set_xlim(real.index[0], real.index[-1])
    fig.tight_layout()
    return save(fig, path)
