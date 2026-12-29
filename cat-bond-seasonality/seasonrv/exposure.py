"""Covered seasons and remaining expected loss."""

import numpy as np
import pandas as pd

from .hazard import year_phase


def season_position(dates, curve):
    """Calendar year plus the share of that year's hazard already elapsed.

    Rises by exactly one per calendar year, slowly in winter and quickly at the
    peak, so differences between two dates count hurricane seasons.
    """
    idx = pd.DatetimeIndex(dates)
    return np.asarray(idx.year) + curve.cumulative(year_phase(idx))


def covered_seasons(asof, cover_start, cover_end, curve):
    """Seasons of hazard between max(asof, cover_start) and cover_end."""
    asof = pd.DatetimeIndex(asof)
    start = pd.DatetimeIndex(cover_start)
    begin = asof.where(asof >= start, start)
    n = season_position(cover_end, curve) - season_position(begin, curve)
    return np.maximum(n, 0.0)


def remaining_el(el_annual_bp, seasons, years_left):
    """Expected loss still ahead, expressed per year of remaining life (bp)."""
    return np.asarray(el_annual_bp) * np.asarray(seasons) / np.asarray(years_left)
