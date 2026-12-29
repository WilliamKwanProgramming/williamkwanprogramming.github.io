"""Synthetic inputs: hurricane landfall dates, a bond universe and monthly quotes.

Every number here is invented. The generator has a known seasonal density and a
known pricing rule so that the estimators in the other modules can be checked
against the truth.
"""

import numpy as np
import pandas as pd

from .exposure import covered_seasons, remaining_el
from .hazard import N_BINS, curve_from_density
from .margin import price_from_margin


def true_density(n_bins=N_BINS):
    """Invented seasonal density: a sharp September peak on a broader summer hump."""
    u = (np.arange(n_bins) + 0.5) / n_bins

    def bump(centre, sd):
        d = (u - centre + 0.5) % 1.0 - 0.5
        return np.exp(-0.5 * (d / sd) ** 2) / sd

    dens = 0.75 * bump(0.70, 0.055) + 0.25 * bump(0.58, 0.10)
    return dens / dens.sum()


def simulate_landfalls(rng, n_years=170, rate=1.7, first_year=1851):
    """Landfall dates with Poisson annual counts and the invented seasonal density."""
    dens = true_density()
    out = []
    for year in range(first_year, first_year + n_years):
        n = rng.poisson(rate)
        if n == 0:
            continue
        days = pd.Timestamp(year, 12, 31).dayofyear
        u = (rng.choice(len(dens), size=n, p=dens) + rng.random(n)) / len(dens)
        offsets = np.minimum((u * days).astype(int), days - 1)
        out.extend(pd.Timestamp(year, 1, 1) + pd.to_timedelta(offsets, unit="D"))
    return pd.DatetimeIndex(sorted(out))


def make_bonds(rng, n_deals=70, first_issue="2019-01-01", last_issue="2023-12-31"):
    """Invented deals with one to three tranches each."""
    t0, t1 = pd.Timestamp(first_issue), pd.Timestamp(last_issue)
    rows = []
    for d in range(n_deals):
        issue = t0 + pd.Timedelta(days=int(rng.integers(0, (t1 - t0).days)))
        term = int(rng.choice([2, 3, 4], p=[0.2, 0.6, 0.2]))
        maturity = issue + pd.DateOffset(years=term)
        base_el = float(np.exp(rng.normal(np.log(120.0), 0.5)))
        n_tr = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
        for j in range(n_tr):
            el = base_el * [1.0, 1.9, 3.3][j] * float(np.exp(rng.normal(0, 0.1)))
            rows.append({
                "bond": f"SYN-{d + 1:03d}-{'ABC'[j]}",
                "deal": f"SYN-{d + 1:03d}",
                "cover_start": issue,
                "maturity": maturity,
                "el_annual_bp": round(el, 1),
            })
    return pd.DataFrame(rows)


def make_quotes(rng, bonds, seasonal_weight=0.7, first_date="2020-01-31",
                last_date="2024-12-31", min_days=120, exponent=0.8, floor_bp=80.0,
                level=2.1):
    """Month-end clean prices for the live bonds.

    The synthetic market prices a blend of remaining and annual expected loss,

        ln r = w ln(remaining EL) + (1 - w) ln(annual EL),
        spread = floor + exp(a_t + exponent * ln r + deal effect + noise),

    with w = seasonal_weight. w = 0 gives a market that ignores the calendar.
    The risk period of each bond is its whole life.
    """
    curve = curve_from_density(true_density())
    dates = pd.date_range(first_date, last_date, freq="ME")

    a, a_t = level, []
    for _ in dates:
        a = level + 0.9 * (a - level) + rng.normal(0, 0.04)
        a_t.append(a)
    deal_fx = {d: rng.normal(0, 0.12) for d in bonds["deal"].unique()}
    noise = {b: 0.0 for b in bonds["bond"]}

    frames = []
    for date, a in zip(dates, a_t):
        live = bonds[(bonds["cover_start"] < date)
                     & ((bonds["maturity"] - date).dt.days >= min_days)].copy()
        if live.empty:
            continue
        live["date"] = date
        tau = (live["maturity"] - date).dt.days.to_numpy() / 365.0
        seasons = covered_seasons(live["date"], live["cover_start"], live["maturity"], curve)
        rem = np.maximum(remaining_el(live["el_annual_bp"], seasons, tau), 1.0)
        ln_r = (seasonal_weight * np.log(rem)
                + (1 - seasonal_weight) * np.log(live["el_annual_bp"].to_numpy()))
        eps = []
        for b in live["bond"]:
            noise[b] = 0.7 * noise[b] + rng.normal(0, 0.06)
            eps.append(noise[b])
        fx = live["deal"].map(deal_fx).to_numpy()
        live["true_spread_bp"] = floor_bp + np.exp(a + exponent * ln_r + fx + np.array(eps))
        frames.append(live)
    panel = pd.concat(frames, ignore_index=True)

    first = panel.groupby("bond")["true_spread_bp"].transform("first")
    panel["coupon_spread_bp"] = (first / 25.0).round() * 25.0
    panel["clean_price"] = [
        round(price_from_margin(s, c, d, m), 2)
        for s, c, d, m in zip(panel["true_spread_bp"], panel["coupon_spread_bp"],
                              panel["date"], panel["maturity"])
    ]
    cols = ["date", "bond", "deal", "cover_start", "maturity",
            "el_annual_bp", "coupon_spread_bp", "clean_price"]
    return panel[cols]
