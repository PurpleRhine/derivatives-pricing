import numpy as np
import pytest

from derivpricing.black_scholes import black_price, bs_greeks, bs_price, implied_vol


def test_known_value_hull():
    # Hull, Options Futures and Other Derivatives, Example 15.6: call 4.76, put 0.81
    assert float(bs_price(42, 40, 0.5, 0.10, 0.20)) == pytest.approx(4.76, abs=0.005)
    assert float(bs_price(42, 40, 0.5, 0.10, 0.20, call=False)) == pytest.approx(0.81, abs=0.005)


def test_put_call_parity():
    S, K, T, r, q, s = 100, 95, 0.7, 0.03, 0.01, 0.25
    c, p = bs_price(S, K, T, r, s, q), bs_price(S, K, T, r, s, q, call=False)
    assert float(c - p) == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T))


def test_implied_vol_roundtrip():
    for call in (True, False):
        for sigma in (0.08, 0.2, 0.6):
            price = float(black_price(100, 110, 0.5, sigma, 0.98, call))
            assert implied_vol(price, 100, 110, 0.5, 0.98, call) == pytest.approx(sigma, abs=1e-7)
    assert np.isnan(implied_vol(0.0, 100, 90, 1.0))          # below intrinsic value -> no solution


def test_greeks_against_finite_differences():
    S, K, T, r, s, h = 100.0, 105.0, 0.5, 0.02, 0.3, 1e-4
    g = bs_greeks(S, K, T, r, s)
    up, dn = float(bs_price(S + h, K, T, r, s)), float(bs_price(S - h, K, T, r, s))
    mid = float(bs_price(S, K, T, r, s))
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((up - 2 * mid + dn) / h**2, rel=1e-3)
    assert g["vega"] == pytest.approx((float(bs_price(S, K, T, r, s + h)) - float(bs_price(S, K, T, r, s - h))) / (2 * h), rel=1e-5)
