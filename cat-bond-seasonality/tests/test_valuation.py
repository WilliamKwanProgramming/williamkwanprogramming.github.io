import numpy as np
import pandas as pd

from seasonrv import evaluate, peers


def power_law_cross_section(rng, n_deals=20, b=0.7, noise=0.0):
    rows = []
    for d in range(n_deals):
        for j in range(2):
            r = float(np.exp(rng.uniform(np.log(30), np.log(900))))
            rows.append({"deal": d, "risk": r, "tau": rng.uniform(0.5, 3.0),
                         "margin_bp": 12.0 * r ** b * np.exp(rng.normal(0, noise))})
    return pd.DataFrame(rows)


def test_exact_power_law_is_recovered():
    xs = power_law_cross_section(np.random.default_rng(0))
    implied, b = peers.value_cross_section(xs, "risk")
    assert np.allclose(b, 0.7)
    assert np.allclose(implied, xs["margin_bp"])


def test_own_deal_never_sets_its_own_value():
    xs = power_law_cross_section(np.random.default_rng(1))
    base, _ = peers.value_cross_section(xs, "risk", exponent=0.7)
    bumped = xs.copy()
    bumped.loc[bumped["deal"] == 3, "margin_bp"] *= 5.0
    moved, _ = peers.value_cross_section(bumped, "risk", exponent=0.7)
    own = (xs["deal"] == 3).to_numpy()
    assert np.allclose(moved[own], base[own])


def test_too_few_other_deals_gives_no_value():
    xs = power_law_cross_section(np.random.default_rng(2), n_deals=3)
    implied, _ = peers.value_cross_section(xs, "risk", k=8)
    assert np.isnan(implied).all()


def test_conformal_range_covers_at_about_the_nominal_rate():
    rng = np.random.default_rng(3)
    q = evaluate.conformal_halfwidth(np.abs(rng.normal(size=2000)), 0.9)
    cov = evaluate.coverage(np.abs(rng.normal(size=20000)), q)
    assert abs(cov - 0.9) < 0.02
    assert evaluate.conformal_halfwidth([0.1, 0.2], 0.9) == np.inf


def test_grouped_bootstrap_is_wider_than_treating_rows_as_independent():
    rng = np.random.default_rng(4)
    clusters = np.repeat(np.arange(30), 40)
    values = np.repeat(rng.normal(0, 10, 30), 40) + rng.normal(0, 1, 1200)
    by_deal = evaluate.grouped_bootstrap_mean(values, clusters, np.random.default_rng(5))
    by_row = evaluate.grouped_bootstrap_mean(values, np.arange(1200), np.random.default_rng(5))
    assert by_deal["hi"] - by_deal["lo"] > 3 * (by_row["hi"] - by_row["lo"])
    assert by_deal["lo"] < values.mean() < by_deal["hi"]


def test_grouped_bootstrap_detects_a_clear_shift_and_is_reproducible():
    rng = np.random.default_rng(6)
    clusters = np.repeat(np.arange(40), 10)
    values = 5.0 + rng.normal(0, 2, 400)
    a = evaluate.grouped_bootstrap_mean(values, clusters, np.random.default_rng(7))
    b = evaluate.grouped_bootstrap_mean(values, clusters, np.random.default_rng(7))
    assert a["lo"] > 0
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"])
