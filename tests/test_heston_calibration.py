import numpy as np
import pandas as pd
import pytest
from scipy.stats import lognorm

from derivpricing.black_scholes import black_price, implied_vol
from derivpricing.calibration import breeden_litzenberger, calibrate_heston, robust_smile_fit
from derivpricing.fourier import call_price_integral
from derivpricing.heston import HestonParams, heston_call_prices, heston_charfn, heston_mc_paths
from derivpricing.market_data import implied_forwards

P = HestonParams(v0=0.04, kappa=1.5, theta=0.05, sigma=0.6, rho=-0.7)


def test_heston_fft_integral_and_monte_carlo_agree():
    F, T, K = 100.0, 1.0, 105.0
    integral = call_price_integral(heston_charfn(P, F, T), F, K)
    assert heston_call_prices(P, F, T, [K])[0] == pytest.approx(integral, abs=1e-4)
    ST = heston_mc_paths(P, 100.0, T, 0.0, 200_000, 200, seed=1)
    pay = np.maximum(ST - K, 0)
    assert abs(pay.mean() - integral) < 4 * pay.std() / np.sqrt(pay.size)


def test_heston_reduces_to_black_scholes_without_vol_of_vol():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=1e-4, rho=0.0)
    assert call_price_integral(heston_charfn(p, 100, 1), 100, 110) == pytest.approx(float(black_price(100, 110, 1, 0.2)), abs=1e-5)


def test_negative_rho_creates_downward_skew():
    F, T = 100.0, 0.5
    strikes = np.array([85.0, 100.0, 115.0])
    calls = heston_call_prices(P, F, T, strikes)
    ivs = [implied_vol(c, F, k, T) for c, k in zip(calls, strikes)]
    assert ivs[0] > ivs[1] > ivs[2]


def test_calibration_recovers_parameters_from_synthetic_surface():
    rows = []
    for T in (0.25, 0.5, 1.0, 2.0):
        F, D = 100 * np.exp(0.03 * T), np.exp(-0.03 * T)
        strikes = F * np.linspace(0.8, 1.2, 15)
        calls = heston_call_prices(P, F, T, strikes, D)
        for k, c in zip(strikes, calls):
            iv = implied_vol(c, F, k, T, D)
            rows.append({"expiry": f"T{T}", "type": "call", "strike": k, "price": c,
                         "T": T, "F": F, "D": D, "iv": iv})
    fit, stats = calibrate_heston(pd.DataFrame(rows))
    assert stats["rmse_vol_pts"] < 0.05
    assert fit.rho == pytest.approx(P.rho, abs=0.05)
    assert fit.v0 == pytest.approx(P.v0, abs=0.003)


def test_breeden_litzenberger_recovers_lognormal_density():
    F, T, sigma = 100.0, 0.5, 0.2
    strikes = np.linspace(50, 160, 1101)
    k, q = breeden_litzenberger(strikes, black_price(F, strikes, T, sigma), 1.0)
    s = sigma * np.sqrt(T)
    exact = lognorm(s=s, scale=F * np.exp(-0.5 * s**2)).pdf(k)
    assert np.max(np.abs(q - exact)) < 1e-4


def test_robust_smile_fit_ignores_outliers():
    x = np.linspace(-0.2, 0.2, 60)
    true = 0.2 - 0.3 * x + 0.5 * x**2
    noisy = true.copy()
    noisy[::10] += 0.1                                    # stale quotes, 10 vol points too high
    fit = robust_smile_fit(x, noisy)
    assert np.max(np.abs(fit(x) - true)) < 0.005


def test_forward_from_put_call_parity():
    F_true, T, r = 5000.0, 0.5, 0.04
    D = np.exp(-r * T)
    strikes = np.arange(4800, 5201, 25.0)
    calls = black_price(F_true, strikes, T, 0.2, D, True)
    puts = black_price(F_true, strikes, T, 0.2, D, False)
    df = pd.DataFrame({"expiry": "x", "T": T, "spot": 4950.0,
                       "strike": np.r_[strikes, strikes], "price": np.r_[calls, puts],
                       "type": ["call"] * len(strikes) + ["put"] * len(strikes)})
    fwd = implied_forwards(df, rate=r)
    assert fwd.loc["x", "F"] == pytest.approx(F_true, rel=1e-9)
    fwd_reg = implied_forwards(df)
    assert fwd_reg.loc["x", "D"] == pytest.approx(D, rel=1e-9)
