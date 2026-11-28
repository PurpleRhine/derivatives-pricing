import numpy as np
import pytest

from derivpricing import monte_carlo as mc
from derivpricing.binomial import crr_price
from derivpricing.black_scholes import bs_price
from derivpricing.fourier import bs_charfn, call_price_integral, fft_call_prices
from derivpricing.lsm import lsm_american_put
from derivpricing.pde import crank_nicolson

S, K, T, R, SIGMA = 100.0, 105.0, 1.0, 0.03, 0.2
REF = float(bs_price(S, K, T, R, SIGMA))
F, D = S * np.exp(R * T), np.exp(-R * T)


def test_all_european_methods_agree_with_black_scholes():
    assert crr_price(S, K, T, R, SIGMA, 2000) == pytest.approx(REF, abs=2e-3)
    assert crank_nicolson(S, K, T, R, SIGMA) == pytest.approx(REF, abs=1e-3)
    assert D * call_price_integral(bs_charfn(F, T, SIGMA), F, K) == pytest.approx(REF, abs=1e-8)
    assert D * fft_call_prices(bs_charfn(F, T, SIGMA), [K])[0] == pytest.approx(REF, abs=1e-5)


def test_monte_carlo_estimators_are_unbiased_and_reduce_variance():
    plain = mc.mc_european_call(S, K, T, R, SIGMA, 200_000, "plain")
    both = mc.mc_european_call(S, K, T, R, SIGMA, 200_000, "both")
    for res in (plain, both):
        lo, hi = res.ci95
        assert lo < REF < hi
    assert both.std_error < plain.std_error / 3


def test_importance_sampling_and_asian_control_variate():
    exact = float(bs_price(S, 160, T, R, SIGMA))
    plain, shifted = mc.mc_call_importance_sampling(S, 160, T, R, SIGMA, 100_000)
    assert abs(shifted.price - exact) < 4 * shifted.std_error
    assert shifted.std_error < plain.std_error / 5
    a_plain = mc.mc_asian_call(S, 100, T, R, SIGMA, 50_000, 50, "plain")
    a_cv = mc.mc_asian_call(S, 100, T, R, SIGMA, 50_000, 50, "control")
    assert a_cv.std_error < a_plain.std_error / 10
    assert abs(a_cv.price - a_plain.price) < 4 * a_plain.std_error


def test_geometric_asian_closed_form_matches_simulation():
    paths = mc.gbm_paths(S, T, R, SIGMA, 400_000, 12, seed=3)
    geo = np.exp(-R * T) * np.maximum(np.exp(np.log(paths).mean(axis=1)) - 100, 0)
    assert geo.mean() == pytest.approx(mc.geometric_asian_call(S, 100, T, R, SIGMA, 12), abs=4 * geo.std() / np.sqrt(geo.size))


def test_barrier_bridge_correction_removes_bias():
    exact = mc.down_and_out_call_closed_form(S, 100, 90, T, R, SIGMA)
    raw = mc.mc_down_and_out_call(S, 100, 90, T, R, SIGMA, 100_000, 52, bridge_correction=False)
    fixed = mc.mc_down_and_out_call(S, 100, 90, T, R, SIGMA, 100_000, 52, bridge_correction=True)
    assert raw.price - exact > 5 * raw.std_error            # discrete monitoring overprices
    assert abs(fixed.price - exact) < 4 * fixed.std_error


def test_american_put_methods_agree():
    crr = crr_price(100, 100, 1, 0.06, 0.2, 2000, call=False, american=True)
    assert crr > float(bs_price(100, 100, 1, 0.06, 0.2, call=False))   # early-exercise premium
    assert crank_nicolson(100, 100, 1, 0.06, 0.2, 600, 600, call=False, american=True) == pytest.approx(crr, abs=5e-3)
    lsm = lsm_american_put(100, 100, 1, 0.06, 0.2, 100_000, 50)
    assert abs(lsm.price - crr) < 0.03                     # LSM is slightly low-biased
    # without dividends an American call is worth the same as the European call
    assert crr_price(100, 100, 1, 0.06, 0.2, 1000, american=True) == pytest.approx(crr_price(100, 100, 1, 0.06, 0.2, 1000))
