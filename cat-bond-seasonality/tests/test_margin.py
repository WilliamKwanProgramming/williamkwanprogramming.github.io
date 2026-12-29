import numpy as np
import pytest

from seasonrv.margin import margin_from_price, payment_dates, price_from_margin


@pytest.mark.parametrize("margin_bp", [150.0, 700.0, 1800.0])
@pytest.mark.parametrize("asof", ["2024-01-15", "2024-02-29", "2024-05-31"])
def test_round_trip(margin_bp, asof):
    price = price_from_margin(margin_bp, 650.0, asof, "2026-06-07")
    assert np.isclose(margin_from_price(price, 650.0, asof, "2026-06-07"), margin_bp, atol=1e-6)


def test_par_bond_margin_near_its_coupon():
    # not exact: periods are measured in actual days over 365
    assert abs(margin_from_price(100.0, 600.0, "2025-04-10", "2027-04-10") - 600.0) < 1.0


def test_lower_price_means_higher_margin_and_short_bonds_are_more_sensitive():
    asof = "2024-01-15"
    m_long = [margin_from_price(p, 700.0, asof, "2027-01-15") for p in (101, 99, 97)]
    assert m_long[0] < m_long[1] < m_long[2]
    short = margin_from_price(97, 700.0, asof, "2025-01-15") - margin_from_price(99, 700.0, asof, "2025-01-15")
    assert short > m_long[2] - m_long[1]


def test_schedule_steps_back_from_maturity():
    prev, dates = payment_dates("2024-01-20", "2024-12-10")
    assert str(prev.date()) == "2023-12-10"
    assert [str(d.date()) for d in dates] == ["2024-03-10", "2024-06-10", "2024-09-10", "2024-12-10"]


def test_matured_bond_has_no_margin():
    assert np.isnan(margin_from_price(100.0, 700.0, "2025-01-01", "2024-12-31"))
