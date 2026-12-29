import numpy as np
import pytest

from cbselect import matching, montecarlo


@pytest.fixture(scope="module")
def cfg():
    return montecarlo.Settings(draws=6)


def test_same_seed_gives_identical_results(market, cfg):
    a = montecarlo.run_simulation(market, cfg)
    b = montecarlo.run_simulation(market, cfg)
    np.testing.assert_array_equal(a.scores, b.scores)
    assert a.scores.shape == (cfg.draws, len(a.option_names))
    assert np.all(a.scores[:, a.option_names.index("CASH")] == 0.0)


def test_book_equal_to_index_has_no_active_return(market, cfg):
    res = montecarlo.run_simulation(market, cfg, book_w=market.index_w)
    assert np.all(res.book["te"] < 1e-6)
    assert np.all(np.abs(res.book["mean"]) < 1e-6)


def test_buying_at_the_ask_costs_the_bid_ask(market, cfg):
    at_mid = montecarlo.run_simulation(market, cfg, book_w=market.index_w)
    at_ask = montecarlo.run_simulation(market, cfg, book_w=market.index_w, book_at_ask=True)
    b = market.bonds
    cost = float(((b["ask"] - b["mid"]) / b["ask"]) @ market.index_w)
    drag = at_mid.book["mean"] - at_ask.book["mean"]
    assert np.all(drag > 0)
    np.testing.assert_allclose(drag, cost, rtol=0.15)


def test_matched_book_meets_its_constraints(market, cfg):
    b = market.bonds
    peril = b["peril_idx"].to_numpy()
    el = b["el_horizon"].to_numpy()
    forecast = np.median(montecarlo.run_simulation(market, cfg).forecast, axis=0)
    cap = 0.08
    w = matching.match_book(forecast, peril, el, market.index_w, cap)
    assert abs(w.sum() - 1.0) < 1e-9
    assert w.min() >= 0.0 and w.max() <= cap + 1e-9
    for p in np.unique(peril):
        assert abs(w[peril == p].sum() - market.index_w[peril == p].sum()) < 1e-7
    assert el @ w <= el @ market.index_w + 1e-9

    # A feasible alternative cannot have a higher forecast than the optimum.
    loose = matching.match_book(forecast, peril, el, market.index_w, 0.20)
    assert forecast @ loose >= forecast @ w - 1e-9


def test_infeasible_cap_is_reported(market):
    b = market.bonds
    with pytest.raises(ValueError):
        matching.match_book(
            np.ones(len(b)), b["peril_idx"].to_numpy(), b["el_horizon"].to_numpy(), market.index_w, 0.001
        )
