import numpy as np

from cbselect import events, pricing


def test_layer_expected_loss_lies_between_exhaustion_and_attachment():
    scen = events.make_scenarios(20_000, 3, seed=1)
    peril = np.array([0, 1, 4])
    drivers = events.bond_drivers(scen, peril)
    attach_p = np.array([0.05, 0.03, 0.02])
    exhaust_p = np.array([0.03, 0.01, 0.015])
    attach, exhaust = events.calibrate_layers(drivers, attach_p, exhaust_p)
    loss = events.loss_fraction(drivers, attach, exhaust)
    assert loss.min() >= 0.0 and loss.max() <= 1.0
    np.testing.assert_allclose((loss > 0).mean(axis=0), attach_p, atol=0.002)
    el = loss.mean(axis=0)
    assert np.all(el > exhaust_p) and np.all(el < attach_p)


def test_bond_maturing_before_the_wind_season_carries_little_loss():
    scen = events.make_scenarios(20_000, 2, seed=2)
    peril = np.array([0, 0])
    drivers = events.bond_drivers(scen, peril)
    attach, exhaust = events.calibrate_layers(drivers, np.full(2, 0.05), np.full(2, 0.03))
    mask = events.exposure_mask(scen, peril, [0.45, 3.0])
    el = events.loss_fraction(drivers, attach, exhaust, mask=mask).mean(axis=0)
    assert el[0] < 0.15 * el[1]


def test_positive_shift_raises_expected_loss():
    scen = events.make_scenarios(10_000, 1, seed=3)
    drivers = events.bond_drivers(scen, np.array([1]))
    attach, exhaust = events.calibrate_layers(drivers, np.array([0.04]), np.array([0.02]))
    base = events.loss_fraction(drivers, attach, exhaust).mean()
    worse = events.loss_fraction(drivers, attach, exhaust, shift=np.float32(0.2)).mean()
    assert worse > base


def test_par_bond_with_no_loss_and_no_spread_move_earns_its_spread():
    x = pricing.horizon_excess_return(100.0, 0.06, 0.06, 2.5, 0.0, 0.04)
    assert abs(x - 0.06) < 1e-12


def test_total_loss_leaves_half_a_coupon():
    x = pricing.horizon_excess_return(100.0, 0.08, 0.08, 2.0, 1.0, 0.04)
    assert abs(x - (-1.0 + 0.04)) < 1e-12


def test_wider_spread_lowers_price_and_short_bond_ignores_it():
    tight = pricing.horizon_excess_return(100.0, 0.06, 0.05, 3.0, 0.0, 0.04)
    wide = pricing.horizon_excess_return(100.0, 0.06, 0.08, 3.0, 0.0, 0.04)
    assert tight > 0.06 > wide
    short = pricing.horizon_excess_return(100.0, 0.06, 0.20, 0.5, 0.0, 0.04)
    assert abs(short - 0.03) < 1e-12
