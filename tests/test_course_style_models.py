import numpy as np
import pytest

from derivpricing.black_scholes import bs_greeks, bs_price
from derivpricing.heston import HestonParams, heston_call_prices, simulate_Heston, to_course_notation
from derivpricing.merton import call_Merton
from derivpricing.pde import call_BS_FiDi_CN


def test_merton_without_jumps_is_black_scholes():
    assert call_Merton(100, 105, 1.0, 1.0, 0.2, 0.0, 0.0, 0.1)[0] == pytest.approx(float(bs_price(100, 105, 1, 0, 0.2)), abs=1e-5)


def test_merton_matches_monte_carlo():
    rng = np.random.default_rng(seed=20)
    F, T, K, sigma, lamb, beta, gamma = 100.0, 0.5, 95.0, 0.15, 2.0, -0.1, 0.15
    N = 400_000
    n_jumps = rng.poisson(lamb * T, N)
    jumps = beta * n_jumps + gamma * np.sqrt(n_jumps) * rng.normal(size=N)   # sum of n_jumps normals
    mu = -sigma**2 / 2 - lamb * (np.exp(beta + 0.5 * gamma**2) - 1)
    S_T = F * np.exp(mu * T + sigma * np.sqrt(T) * rng.normal(size=N) + jumps)
    payoff = np.maximum(S_T - K, 0)
    assert abs(payoff.mean() - call_Merton(F, K, T, 1.0, sigma, lamb, beta, gamma)[0]) < 4 * payoff.std() / np.sqrt(N)


def test_course_notation_and_heston_simulation():
    p = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7)
    c = to_course_notation(p)
    assert c["kappa"] / c["lamb"] == pytest.approx(p.theta)        # long-run variance
    S, gamma = simulate_Heston(100, 1.0, 0.03, c["gam0"], c["kappa"], c["lamb"], c["sig_tilde"], c["rho"], 100_000, 50)
    assert gamma.min() >= 0                                         # exact simulation: never negative
    assert gamma[:, -1].mean() == pytest.approx(p.theta + (p.v0 - p.theta) * np.exp(-p.kappa), rel=0.02)
    payoff = np.exp(-0.03) * np.maximum(S[:, -1] - 105, 0)
    ref = heston_call_prices(p, 100 * np.exp(0.03), 1.0, [105.0], np.exp(-0.03))[0]
    assert abs(payoff.mean() - ref) < 4 * payoff.std() / np.sqrt(payoff.size)


def test_crank_nicolson_surface_matches_black_scholes():
    t, S, V = call_BS_FiDi_CN(0.03, 0.2, -1.0, 0.7, 500, 400, 1.0, 100)   # boundaries far enough away
    assert t[0] == 0 and t[-1] == pytest.approx(1.0)
    for j in (0, 200, 380):
        mask = (S > 70) & (S < 130)
        exact = bs_price(S[mask], 100, 1.0 - t[j], 0.03, 0.2)
        assert np.max(np.abs(V[j, mask] - exact)) < 2e-3
    gamma = np.gradient(np.gradient(V[200], S), S)
    i = np.argmin(np.abs(S - 100))
    assert gamma[i] == pytest.approx(bs_greeks(S[i], 100, 0.5, 0.03, 0.2)["gamma"], rel=0.02)
