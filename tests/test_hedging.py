import numpy as np

from derivpricing.hedging import gbm_paths_with_start, hedge_short_call


def test_hedging_error_shrinks_with_more_frequent_rebalancing():
    paths = gbm_paths_with_start(100, 0.25, 0.03, 0.2, 20_000, 63, seed=1)
    daily = hedge_short_call(paths, 100, 0.25, 0.03, 0.2, 0.2, 1)
    weekly = hedge_short_call(paths, 100, 0.25, 0.03, 0.2, 0.2, 5)
    assert abs(daily.mean()) < 0.02                       # fair price -> zero expected P&L
    assert weekly.std() / daily.std() > 1.8               # roughly sqrt(5) = 2.2


def test_selling_above_realised_vol_earns_money():
    paths = gbm_paths_with_start(100, 0.25, 0.03, 0.2, 20_000, 63, seed=2)
    rich = hedge_short_call(paths, 100, 0.25, 0.03, 0.25, 0.25, 1)
    cheap = hedge_short_call(paths, 100, 0.25, 0.03, 0.15, 0.15, 1)
    assert rich.mean() > 0.5 and cheap.mean() < -0.5
