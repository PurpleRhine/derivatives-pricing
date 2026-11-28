"""Benchmark of numerical pricing methods and variance-reduction techniques.

Part 1: one European call priced with six methods at increasing resolution, compared with the
        Black-Scholes closed form: accuracy vs. runtime.
Part 2: variance-reduction factors of Monte Carlo techniques at the same number of paths.

Run from the project root:
    python scripts/run_numerical_methods.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from derivpricing import monte_carlo as mc
from derivpricing.binomial import crr_price
from derivpricing.black_scholes import bs_price
from derivpricing.fourier import bs_charfn, call_price_integral, fft_call_prices
from derivpricing.pde import crank_nicolson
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


def variance_reduction(n: int = 100_000) -> tuple[pd.DataFrame, dict]:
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

    # Running estimate for the Asian call: plain vs. control variate, on nested samples
    ns = np.unique(np.logspace(2, np.log10(n), 25).astype(int))
    plain_est = [mc.mc_asian_call(S, 100, T, R, SIGMA, m, 50, "plain", seed=1) for m in ns]
    cv_est = [mc.mc_asian_call(S, 100, T, R, SIGMA, m, 50, "control", seed=1) for m in ns]
    reference = mc.mc_asian_call(S, 100, T, R, SIGMA, 1_000_000, 50, "control", seed=99).price
    running = {"n": ns, "reference": reference,
               "plain": (np.array([e.price for e in plain_est]), np.array([e.std_error for e in plain_est])),
               "control": (np.array([e.price for e in cv_est]), np.array([e.std_error for e in cv_est]))}
    return pd.DataFrame(rows), running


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
    vr, running = variance_reduction()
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
    plot_variance_reduction(vr, running, ROOT / "figures" / "variance_reduction.png")


if __name__ == "__main__":
    main()
