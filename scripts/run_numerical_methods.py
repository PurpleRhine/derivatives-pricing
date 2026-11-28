"""Benchmark of numerical pricing methods and variance-reduction techniques.

Part 1: one European call priced with six methods at increasing resolution, compared with the
        Black-Scholes closed form: accuracy vs. runtime.
Part 2: variance-reduction factors of Monte Carlo techniques at the same number of paths.

Run from the project root:
    python scripts/run_numerical_methods.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from derivpricing import monte_carlo as mc
from derivpricing.binomial import crr_price
from derivpricing.black_scholes import bs_greeks, bs_price
from derivpricing.fourier import bs_charfn, call_price_integral, fft_call_prices
from derivpricing.pde import call_BS_FiDi_theta, crank_nicolson
from derivpricing.plotting import plot_accuracy_vs_runtime, plot_variance_reduction

ROOT = Path(__file__).resolve().parents[1]
S, K, T, R, SIGMA = 100.0, 105.0, 1.0, 0.03, 0.20


def timed(fn, repeats: int = 3):
    """Return (result, best runtime in seconds) of fn()."""
    best, out = np.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def benchmark() -> pd.DataFrame:
    ref = float(bs_price(S, K, T, R, SIGMA))
    F, D = S * np.exp(R * T), np.exp(-R * T)
    rows = []

    for n in [25, 50, 100, 200, 400, 800, 1600, 3200]:
        p, t = timed(lambda: crr_price(S, K, T, R, SIGMA, n))
        rows.append(("Binomial tree (CRR)", n, t, abs(p - ref)))
    for n in [25, 50, 100, 200, 400, 800]:
        p, t = timed(lambda: crank_nicolson(S, K, T, R, SIGMA, n_space=2 * n, n_time=n))
        rows.append(("PDE: Crank-Nicolson", n, t, abs(p - ref)))
    for n in [256, 512, 1024, 2048, 4096, 8192]:
        p, t = timed(lambda: D * fft_call_prices(bs_charfn(F, T, SIGMA), [K], n=n, eta=0.25)[0])
        rows.append(("Fourier: Carr-Madan FFT", n, t, max(abs(p - ref), 1e-12)))
    p, t = timed(lambda: D * call_price_integral(bs_charfn(F, T, SIGMA), F, K))
    rows.append(("Fourier: numerical integration", 1, t, max(abs(p - ref), 1e-12)))
    for n in [1_000, 10_000, 100_000, 1_000_000]:
        res, t = timed(lambda: mc.mc_european_call(S, K, T, R, SIGMA, n, "plain"), repeats=1)
        rows.append(("Monte Carlo, plain", n, t, res.std_error))
        res, t = timed(lambda: mc.mc_european_call(S, K, T, R, SIGMA, n, "both"), repeats=1)
        rows.append(("Monte Carlo, antithetic + control variate", n, t, res.std_error))
    return pd.DataFrame(rows, columns=["method", "resolution", "runtime_s", "error"])


def variance_reduction(n: int = 100_000) -> pd.DataFrame:
    rows = []

    def add(case, plain, improved):
        rows.append({"case": case, "plain_price": plain.price, "plain_std_error": plain.std_error,
                     "vr_price": improved.price, "vr_std_error": improved.std_error,
                     "variance_reduction": (plain.std_error / improved.std_error) ** 2})

    plain = mc.mc_european_call(S, K, T, R, SIGMA, n, "plain")
    add("European call: antithetic", plain, mc.mc_european_call(S, K, T, R, SIGMA, n, "antithetic"))
    add("European call: control variate S_T", plain, mc.mc_european_call(S, K, T, R, SIGMA, n, "control"))
    add("European call: antithetic + control", plain, mc.mc_european_call(S, K, T, R, SIGMA, n, "both"))
    p, i = mc.mc_call_importance_sampling(S, 160, T, R, SIGMA, n)
    add("Deep OTM call (K = 160): importance sampling", p, i)
    add("Asian call: geometric Asian control variate",
        mc.mc_asian_call(S, 100, T, R, SIGMA, n, 50, "plain"),
        mc.mc_asian_call(S, 100, T, R, SIGMA, n, 50, "control"))

    return pd.DataFrame(rows)


def barrier_bias(n: int = 200_000) -> pd.DataFrame:
    exact = mc.down_and_out_call_closed_form(S, 100, 90, T, R, SIGMA)
    rows = [{"Method": "Closed form (continuous barrier)", "Price": exact, "Std. error": 0.0}]
    for steps in [12, 52, 252]:
        for bridge in (False, True):
            res = mc.mc_down_and_out_call(S, 100, 90, T, R, SIGMA, n, steps, bridge_correction=bridge)
            rows.append({"Method": f"MC, {steps} steps" + (", Brownian-bridge correction" if bridge else ""),
                         "Price": res.price, "Std. error": res.std_error})
    return pd.DataFrame(rows)


def main() -> None:
    bench = benchmark()
    vr = variance_reduction()
    barrier = barrier_bias()

    (ROOT / "results").mkdir(exist_ok=True)
    bench.to_csv(ROOT / "results" / "benchmark.csv", index=False)
    vr_table = vr[["case", "plain_std_error", "vr_std_error", "variance_reduction"]].rename(columns={
        "case": "Case (100,000 paths)", "plain_std_error": "Std. error plain",
        "vr_std_error": "Std. error with technique", "variance_reduction": "Variance reduction"})
    md = ["## Variance reduction\n", vr_table.to_markdown(index=False, floatfmt=".4g"),
          "\n## Down-and-out call (S = K = 100, barrier 90, T = 1): discretisation bias\n",
          barrier.to_markdown(index=False, floatfmt=".4f")]
    (ROOT / "results" / "numerical_methods.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    plot_accuracy_vs_runtime(bench, ROOT / "figures" / "accuracy_vs_runtime.png")
    plot_variance_reduction(vr, ROOT / "figures" / "variance_reduction.png")
    mc_convergence_funnel()
    finite_difference_schemes()


# ======================================================================================
# Monte Carlo convergence: 20 independent trajectories of estimators (as in Notebook 04)
# ======================================================================================
def mc_convergence_funnel():
    K_asian = 100
    m = 50                      # monitoring dates of the Asian option
    M = 20                      # number of independent trajectories
    N = 10000                   # simulations per trajectory
    paths = mc.gbm_paths(S, T, R, SIGMA, M * N, m, seed=20).reshape(M, N, m)
    disc_payoffs = np.exp(-R * T) * np.maximum(paths.mean(axis=2) - K_asian, 0)        # arithmetic Asian
    disc_geo = np.exp(-R * T) * np.maximum(np.exp(np.log(paths).mean(axis=2)) - K_asian, 0)
    geo_price = mc.geometric_asian_call(S, K_asian, T, R, SIGMA, m)                     # known in closed form
    beta = np.cov(disc_payoffs.ravel(), disc_geo.ravel())[0, 1] / np.var(disc_geo)
    disc_payoffs_CV = disc_payoffs - beta * (disc_geo - geo_price)                      # control variate

    n = np.arange(1, N + 1)
    estimates = np.cumsum(disc_payoffs, axis=1) / n                 # estimator after n simulations
    estimates_CV = np.cumsum(disc_payoffs_CV, axis=1) / n
    true_val = mc.mc_asian_call(S, K_asian, T, R, SIGMA, 1_000_000, m, "control", seed=99).price

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, est, payoffs, title in [(axes[0], estimates, disc_payoffs, "Plain Monte Carlo"),
                                    (axes[1], estimates_CV, disc_payoffs_CV, "Control variate (geometric Asian)")]:
        sigma_sq = np.var(payoffs)
        c_lower = true_val - 1.96 * np.sqrt(sigma_sq / n)
        c_upper = true_val + 1.96 * np.sqrt(sigma_sq / n)
        ax.plot(n[99:], est[:, 99:].T, lw=0.8, alpha=0.8)
        ax.plot(n[99:], c_lower[99:], color="black", ls=":", lw=1.2, label="95% confidence band")
        ax.plot(n[99:], c_upper[99:], color="black", ls=":", lw=1.2)
        ax.axhline(true_val, color="red", lw=1, label="True price")
        ax.set_xscale("log")
        ax.set_xlabel("Number of simulations n (log scale)")
        ax.set_title(f"{title}: 20 trajectories")
        ax.grid(alpha=0.5)
    axes[0].set_ylabel("Price estimate, arithmetic Asian call")
    axes[0].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "mc_convergence_funnel.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: every coloured line is one Monte Carlo estimator as the number of simulations
    # grows. Without variance reduction the 20 estimators still disagree by about +-0.5 after 1,000
    # paths; the 95% band narrows only like 1/sqrt(n). With the geometric Asian as control variate
    # the band is about 37 times narrower, so 1,000 paths already beat a million plain paths.


# ======================================================================================
# Finite differences: explicit vs. implicit vs. Crank-Nicolson (as in Notebook 06)
# ======================================================================================
def finite_difference_schemes():
    r, sigma, K, T = 0.03, 0.2, 100, 1.0
    a, b, m = -1.0, 0.7, 200
    delta_x = (b - a) / m
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # (1) Explicit scheme: stable below the condition sigma^2 dt / dx^2 <= 1, explodes above it
    for lam, color in [(0.95, "#1f5f99"), (1.02, "#c62828")]:
        nu_max = int(np.ceil(sigma**2 * T / (delta_x**2 * lam)))
        t, S, V = call_BS_FiDi_theta(r, sigma, a, b, m, nu_max, T, K, theta=0.0, rannacher_steps=0)
        error = np.abs(V[0] - bs_price(S, K, T, r, sigma))
        axes[0].semilogy(S, error + 1e-12, color=color,
                         label=f"sigma^2 dt / dx^2 = {sigma**2 * (T / nu_max) / delta_x**2:.2f} ({nu_max} steps)")
    axes[0].set_xlim(50, 180)
    axes[0].set_xlabel("Stock price S")
    axes[0].set_ylabel("|error| of the price today (log scale)")
    axes[0].set_title("Explicit scheme: stable or explosive")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.5)

    # (2) Gamma three time steps before expiry: Crank-Nicolson oscillates without Rannacher start steps
    nu_max = 50
    for theta, rannacher, label, color in [(0.5, 0, "Crank-Nicolson", "#c62828"),
                                           (0.5, 2, "Crank-Nicolson + 2 implicit start steps", "#1f5f99"),
                                           (1.0, 0, "Implicit Euler", "#e08a1e")]:
        t, S, V = call_BS_FiDi_theta(r, sigma, a, b, 400, nu_max, T, K, theta=theta, rannacher_steps=rannacher)
        j = len(t) - 4                                   # three time steps before expiry
        gamma = np.gradient(np.gradient(V[j], S), S)
        keep = (S > 85) & (S < 115)
        axes[1].plot(S[keep], gamma[keep], color=color, lw=1.6, label=label)
    axes[1].plot(S[keep], bs_greeks(S[keep], K, T - t[j], r, sigma)["gamma"], color="black", ls="--", lw=1, label="Exact gamma")
    axes[1].set_xlabel("Stock price S")
    axes[1].set_ylabel("Gamma")
    axes[1].set_title(f"Gamma {3 * T / nu_max * 252:.0f} trading days before expiry")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.5)

    # (3) Convergence in the time step: implicit Euler is first order, Crank-Nicolson second order
    exact = float(bs_price(100, K, T, r, sigma))
    steps = np.array([5, 10, 20, 40, 80, 160])
    for theta, label, color in [(1.0, "Implicit Euler", "#e08a1e"), (0.5, "Crank-Nicolson (+ Rannacher)", "#1f5f99")]:
        errors = []
        for nu_max in steps:
            t, S, V = call_BS_FiDi_theta(r, sigma, a, b, 2000, nu_max, T, K, theta=theta, rannacher_steps=2)
            errors.append(abs(np.interp(100, S, V[0]) - exact))
        axes[2].loglog(T / steps, errors, marker="o", color=color, label=label)
    axes[2].loglog(T / steps, 0.02 * (T / steps), color="grey", ls=":", label="slope 1")
    axes[2].loglog(T / steps, 0.02 * (T / steps) ** 2, color="grey", ls="--", label="slope 2")
    axes[2].set_xlabel("Time step dt (years, log scale)")
    axes[2].set_ylabel("|error| at S = K (log scale)")
    axes[2].set_title("Convergence order in time")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.5)
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / "finite_difference_schemes.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: (1) the explicit scheme is cheap but only conditionally stable - 2% beyond the
    # stability limit errors grow by many orders of magnitude. (2) Crank-Nicolson is unconditionally
    # stable but rings at the kink of the payoff: the gamma oscillates and even turns negative,
    # which would be fatal for hedging; two implicit start steps remove it. (3) Implicit Euler
    # converges with order 1 in the time step, Crank-Nicolson with order 2 - ten times smaller time
    # steps reduce the error 10x resp. 100x.


if __name__ == "__main__":
    main()
