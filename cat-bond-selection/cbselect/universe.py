"""An invented universe of cat bonds, an invented index and an invented book.

Nothing here is market data. Bond names, sizes, expected losses, spreads and
prices are generated from a seed.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import events, pricing

RF = 0.04  # flat collateral rate used for discounting


@dataclass
class Market:
    bonds: pd.DataFrame       # one row per bond; the last row is the new issue
    scen: events.Scenarios
    drivers: np.ndarray       # (S, N)
    mask: np.ndarray          # (S, N) event falls before maturity
    index_w: np.ndarray       # (N,) market-value weights, new issue included
    book_w: np.ndarray        # (N,) book weights as shares of NAV
    cash_w: float

    @property
    def candidate(self):
        return len(self.bonds) - 1


def _fair_spread(el, peril_idx, rng):
    """Market spread as a concave function of expected loss plus noise.

    The coefficients are invented. The shape follows the published finding
    that cat bond spreads rise less than proportionally with expected loss
    and that US peak perils pay more.
    """
    peril_premium = np.array([0.006, 0.003, 0.008, 0.0, 0.0])[peril_idx]
    base = 0.018 + 0.55 * el ** 0.75 + peril_premium
    return base * np.exp(0.18 * rng.standard_normal(len(el)))


def make_market(n_secondary=120, n_scen=10_000, seed=7):
    """Build the synthetic market: n_secondary secondary bonds plus one new issue."""
    rng = np.random.default_rng(seed)
    n = n_secondary + 1
    peril_idx = rng.choice(len(events.PERILS), size=n, p=events.PERIL_SHARE)
    years = rng.uniform(0.3, 3.5, n)
    size = np.exp(rng.normal(np.log(150.0), 0.5, n))  # USD m, invented

    attach_prob = np.clip(np.exp(rng.normal(np.log(0.028), 0.7, n)), 0.004, 0.12)
    exhaust_prob = attach_prob * rng.uniform(0.35, 0.85, n)

    # The new issue: a three-year US wind bond.
    c = n - 1
    peril_idx[c], years[c], size[c] = 0, 3.0, 200.0
    attach_prob[c], exhaust_prob[c] = 0.030, 0.018

    scen = events.make_scenarios(n_scen, n, seed + 1)
    drivers = events.bond_drivers(scen, peril_idx)
    attach, exhaust = events.calibrate_layers(drivers, attach_prob, exhaust_prob)
    mask = events.exposure_mask(scen, peril_idx, years)

    full_year = events.loss_fraction(drivers, attach, exhaust)
    el_annual = full_year.mean(axis=0).astype(float)
    el_horizon = (full_year * mask).mean(axis=0).astype(float)

    spread = _fair_spread(el_annual, peril_idx, rng)
    coupon = spread * np.exp(0.20 * rng.standard_normal(n))
    half_ba = rng.uniform(0.10, 0.40, n)  # half the bid-ask, in price points
    # The new issue is bought at par at its issue spread, with no bid-ask.
    coupon[c] = spread[c]
    half_ba[c] = 0.0

    mid = pricing.clean_price(coupon, spread, years, RF)
    bonds = pd.DataFrame(
        {
            "name": [f"SYN-{i + 1:03d}" for i in range(n_secondary)] + ["NEW-ISSUE"],
            "peril": np.array(events.PERILS)[peril_idx],
            "peril_idx": peril_idx,
            "years": years,
            "size": size,
            "el_annual": el_annual,
            "el_horizon": el_horizon,
            "spread": spread,
            "coupon": coupon,
            "mid": mid,
            "ask": mid + half_ba,
            "attach": attach,
            "exhaust": exhaust,
        }
    )

    mv = size * mid
    index_w = mv / mv.sum()

    # An invented book: 40 secondary bonds tilted towards a wide spread over
    # expected loss, plus cash.
    cash_w = 0.05
    margin = np.clip(spread[:n_secondary] - el_annual[:n_secondary], 1e-4, None)
    p = margin**3 / (margin**3).sum()
    held = rng.choice(n_secondary, size=40, replace=False, p=p)
    raw = rng.uniform(0.5, 1.5, held.size)
    book_w = np.zeros(n)
    book_w[held] = (1.0 - cash_w) * raw / raw.sum()

    return Market(bonds, scen, drivers, mask, index_w, book_w, cash_w)
