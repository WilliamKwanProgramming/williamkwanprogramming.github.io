"""Annual maxima and return-period curves."""
import numpy as np


def annual_max(year_index, values, n_years):
    """Largest value per year. Years with no event get 0."""
    out = np.zeros(n_years)
    ok = ~np.isnan(values)
    np.maximum.at(out, year_index[ok], values[ok])
    return out


def return_levels(maxima, periods):
    """Level exceeded on average once every T years, from the empirical distribution."""
    return np.quantile(maxima, 1.0 - 1.0 / np.asarray(periods, dtype=float))


def plotting_points(maxima):
    """Sorted annual maxima with Weibull return periods (n + 1) / rank."""
    v = np.sort(maxima)[::-1]
    return (len(v) + 1.0) / np.arange(1, len(v) + 1), v


def record_envelope(maxima_by_state, n_samples, rng):
    """Range of record-length histories drawn from the event set.

    maxima_by_state has shape (n_states, n_years). One history takes one
    stochastic year per state, which is how a record of n_states seasons
    would look under a different run of the weather. Returns the minimum
    and maximum of the sorted maxima over the histories, by rank.
    """
    n_states, n_years = maxima_by_state.shape
    pick = rng.integers(n_years, size=(n_samples, n_states))
    hist = np.sort(maxima_by_state[np.arange(n_states), pick], axis=1)[:, ::-1]
    return hist.min(axis=0), hist.max(axis=0)
