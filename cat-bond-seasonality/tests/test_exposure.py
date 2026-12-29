import numpy as np
import pandas as pd

from seasonrv import exposure, hazard, synthetic

CURVE = hazard.curve_from_density(synthetic.true_density())


def seasons(asof, start, end):
    return exposure.covered_seasons([asof], [start], [end], CURVE)[0]


def test_whole_calendar_years_count_as_whole_seasons():
    assert np.isclose(seasons("2021-12-31", "2020-06-01", "2024-12-31"), 3.0)


def test_season_position_is_monotone_and_gains_one_per_year():
    days = pd.date_range("2023-01-01", "2025-12-31")
    pos = exposure.season_position(days, CURVE)
    assert np.all(np.diff(pos) >= 0)
    a = exposure.season_position(["2023-08-20", "2024-08-20"], CURVE)
    assert abs(a[1] - a[0] - 1.0) < 0.01


def test_most_of_a_season_is_gone_by_november_and_none_by_cover_end():
    left = seasons("2024-11-01", "2024-01-01", "2024-12-31")
    assert 0 <= left < 0.1
    assert seasons("2025-02-01", "2024-01-01", "2024-12-31") == 0.0


def test_cover_that_has_not_started_counts_from_its_start():
    a = seasons("2024-01-15", "2024-10-01", "2025-12-31")
    b = seasons("2024-10-01", "2024-10-01", "2025-12-31")
    assert np.isclose(a, b)


def test_remaining_el_equals_annual_el_for_whole_years_and_drops_after_the_peak():
    full = exposure.remaining_el(200.0, 2.0, 2.0)
    assert full == 200.0
    asof, end = pd.Timestamp("2024-11-01"), pd.Timestamp("2025-06-01")
    tau = (end - asof).days / 365.0
    late = exposure.remaining_el(200.0, seasons(asof, "2023-06-01", end), tau)
    assert late < 50.0
