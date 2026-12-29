import numpy as np

from cbselect import scoring


def test_delta_ir_from_moments_matches_direct_calculation():
    rng = np.random.default_rng(0)
    a = 0.004 + 0.02 * rng.standard_normal(50_000)
    x = 0.03 + 0.5 * a + 0.05 * rng.standard_normal(50_000)
    delta = 0.02
    new = a + delta * x
    direct = new.mean() / new.std() - a.mean() / a.std()
    cov = np.mean((a - a.mean()) * (x - x.mean()))
    got = scoring.delta_ir(a.mean(), a.var(), x.mean(), x.var(), cov, delta)
    assert abs(got - direct) < 1e-10


def test_holding_cash_has_no_effect():
    assert scoring.delta_ir(0.005, 0.0004, 0.0, 0.0, 0.0, 0.01) == 0.0


def test_hedge_scores_above_an_equal_return_asset_that_adds_risk():
    # Same expected return; one is negatively correlated with the active return.
    hedge = scoring.delta_ir(0.005, 0.0004, 0.02, 0.01, -0.001, 0.01)
    risky = scoring.delta_ir(0.005, 0.0004, 0.02, 0.01, +0.001, 0.01)
    assert hedge > risky


def test_equal_scores_split_evenly():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert scoring.prob_greater(a, a) == 0.5
    assert scoring.prob_greater(a, np.array([0.0, 2.0, 5.0, 5.0])) == 0.375


def test_paired_comparison_sees_through_shared_noise():
    rng = np.random.default_rng(1)
    common = rng.standard_normal(500)
    a = common + 0.05
    b = common
    assert scoring.prob_greater(a, b) == 1.0
    assert scoring.prob_greater(a, rng.permutation(b)) < 0.7


def test_active_metrics_on_a_known_sample():
    active = np.arange(-50, 150) / 1000.0
    m = scoring.active_metrics(active)
    assert abs(m["mean"] - 0.0495) < 1e-12
    assert m["p_beat"] == 149 / 200
    assert abs(m["tail_1pct"] - (-0.0495)) < 1e-12
    assert abs(m["ir"] - m["mean"] / m["te"]) < 1e-12


def test_rank_options_orders_by_median_and_reports_probabilities():
    scores = np.array([[0.1, 0.3, 0.2, 0.0], [0.2, 0.4, 0.1, 0.0], [0.3, 0.5, 0.6, 0.0]])
    names = ["NEW-ISSUE", "B", "INDEX-SLICE", "CASH"]
    kinds = ["new issue", "secondary", "index slice", "cash"]
    t = scoring.rank_options(scores, names, kinds).set_index("option")
    assert list(t.index) == ["B", "NEW-ISSUE", "INDEX-SLICE", "CASH"]
    assert t.loc["B", "p_beats_candidate"] == 1.0
    assert t.loc["NEW-ISSUE", "p_beats_slice"] == 1 / 3
    assert t.loc["CASH", "p_beats_cash"] == 0.5
