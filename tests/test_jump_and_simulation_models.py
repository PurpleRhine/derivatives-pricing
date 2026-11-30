import numpy as np
import pytest

from derivpricing.black_scholes import bs_greeks, bs_price
from derivpricing.heston import HestonParams, heston_call_prices, simulate_Heston, to_simulation_notation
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


def test_simulation_notation_and_heston_simulation():
    p = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7)
    c = to_simulation_notation(p)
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


# --- model comparison, hedging in a Heston world, finite-difference schemes -------------
from derivpricing.fourier import call_price_integral, fft_call_prices  # noqa: E402
from derivpricing.heston import call_Heston_paths, heston_charfn  # noqa: E402
from derivpricing.merton import cf_Bates, cf_Merton  # noqa: E402
from derivpricing.pde import call_BS_FiDi_theta  # noqa: E402


def test_bates_reduces_to_heston_and_merton():
    p = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7)
    u = np.linspace(0.1, 20, 50)
    # no jumps -> Heston
    assert np.allclose(cf_Bates(u, 100, 1.0, p, 0.0, -0.1, 0.1), heston_charfn(p, 100, 1.0)(u))
    # no vol of vol and v0 = theta -> Merton with sigma = sqrt(theta)
    flat = HestonParams(v0=0.04, kappa=1.0, theta=0.04, sigma=1e-6, rho=0.0)
    assert np.allclose(cf_Bates(u, 100, 1.0, flat, 1.5, -0.1, 0.1),
                       cf_Merton(u, 100, 1.0, 0.0, 0.2, 1.5, -0.1, 0.1), atol=1e-6)


def test_vectorised_heston_price_and_delta():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7)
    S = np.array([90.0, 100.0, 110.0])
    v = np.array([0.02, 0.04, 0.09])
    price, delta = call_Heston_paths(S, 100.0, 0.25, 0.03, 0.0, v, p)
    for s_, v_, pr in zip(S, v, price):
        q = HestonParams(v_, p.kappa, p.theta, p.sigma, p.rho)
        F = s_ * np.exp(0.03 * 0.25)
        assert pr == pytest.approx(np.exp(-0.0075) * call_price_integral(heston_charfn(q, F, 0.25), F, 100.0), abs=1e-4)
    up, _ = call_Heston_paths(S + 0.01, 100.0, 0.25, 0.03, 0.0, v, p)
    dn, _ = call_Heston_paths(S - 0.01, 100.0, 0.25, 0.03, 0.0, v, p)
    assert np.allclose(delta, (up - dn) / 0.02, atol=1e-4)


def test_explicit_scheme_stability_condition():
    r, sigma, K, T, a, b, m = 0.03, 0.2, 100, 1.0, -1.0, 0.7, 200
    dx = (b - a) / m
    stable = int(np.ceil(sigma**2 * T / (dx**2 * 0.95)))     # sigma^2 dt / dx^2 = 0.95
    unstable = int(np.ceil(sigma**2 * T / (dx**2 * 1.05)))   # = 1.05
    _, S, V = call_BS_FiDi_theta(r, sigma, a, b, m, stable, T, K, theta=0.0, rannacher_steps=0)
    i = np.argmin(np.abs(S - 100))
    assert abs(V[0, i] - float(bs_price(S[i], K, T, r, sigma))) < 1e-2
    _, _, V_bad = call_BS_FiDi_theta(r, sigma, a, b, m, unstable, T, K, theta=0.0, rannacher_steps=0)
    assert np.abs(V_bad[0]).max() > 1e6


def test_crank_nicolson_needs_rannacher_for_a_smooth_gamma():
    t, S, V_plain = call_BS_FiDi_theta(0.03, 0.2, -1.0, 0.7, 400, 50, 1.0, 100, theta=0.5, rannacher_steps=0)
    _, _, V_smooth = call_BS_FiDi_theta(0.03, 0.2, -1.0, 0.7, 400, 50, 1.0, 100, theta=0.5, rannacher_steps=2)
    j = len(t) - 4
    gamma_plain = np.gradient(np.gradient(V_plain[j], S), S)
    gamma_smooth = np.gradient(np.gradient(V_smooth[j], S), S)
    assert gamma_plain.min() < -0.1                           # oscillation: negative gamma
    assert gamma_smooth.min() > -1e-6
