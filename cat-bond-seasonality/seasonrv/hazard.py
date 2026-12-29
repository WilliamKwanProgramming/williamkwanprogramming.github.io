"""Seasonal hazard curve: Poisson regression of event counts on annual harmonics.

The year is treated as a unit circle. A date maps to a phase u in (0, 1] and
events are counted in equal-width phase bins, so leap years need no special case.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import gammaln

N_BINS = 365


def year_phase(dates):
    """Fraction of the calendar year elapsed at the end of each date."""
    idx = pd.DatetimeIndex(dates)
    days_in_year = np.where(idx.is_leap_year, 366, 365)
    return np.asarray(idx.dayofyear) / days_in_year


def bin_counts(dates, n_bins=N_BINS):
    """Number of events in each phase bin, pooled over all years."""
    u = year_phase(dates)
    b = np.minimum(np.ceil(u * n_bins).astype(int) - 1, n_bins - 1)
    return np.bincount(b, minlength=n_bins).astype(float)


def harmonic_design(n_bins, K):
    """Columns 1, cos(2 pi k u), sin(2 pi k u) for k = 1..K at bin midpoints."""
    u = (np.arange(n_bins) + 0.5) / n_bins
    cols = [np.ones(n_bins)]
    for k in range(1, K + 1):
        cols.append(np.cos(2 * np.pi * k * u))
        cols.append(np.sin(2 * np.pi * k * u))
    return np.column_stack(cols)


def fit_poisson(X, y, max_iter=200, tol=1e-10):
    """Poisson GLM with log link, fitted by iteratively reweighted least squares."""
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-8))
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        XtW = X.T * mu
        new = np.linalg.solve(XtW @ X, XtW @ z)
        # damp large steps: empty winter bins push the linear predictor far negative
        step = new - beta
        scale = min(1.0, 5.0 / max(np.abs(step).max(), 1e-12))
        beta = beta + scale * step
        if np.abs(step).max() < tol:
            break
    mu = np.exp(np.clip(X @ beta, -30, 30))
    loglik = float(np.sum(y * np.log(mu) - mu - gammaln(y + 1)))
    return beta, mu, loglik


@dataclass
class HazardCurve:
    density: np.ndarray   # share of a year's events in each bin, sums to 1
    K: int
    aic: float
    aic_by_K: dict
    dispersion: float     # Pearson chi-square / residual degrees of freedom

    @property
    def n_bins(self):
        return len(self.density)

    @property
    def relative_hazard(self):
        """Density relative to a uniform year (1 means an average day)."""
        return self.density * self.n_bins

    def cumulative(self, u):
        """Share of a year's events that falls before phase u (piecewise linear)."""
        edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        cum = np.concatenate([[0.0], np.cumsum(self.density)])
        return np.interp(u, edges, cum)


def curve_from_density(density):
    d = np.asarray(density, dtype=float)
    return HazardCurve(d / d.sum(), K=0, aic=np.nan, aic_by_K={}, dispersion=np.nan)


def fit_hazard(counts, max_harmonics=5):
    """Fit harmonic Poisson models for K = 1..max_harmonics and keep the lowest AIC."""
    y = np.asarray(counts, dtype=float)
    fits = {}
    for K in range(1, max_harmonics + 1):
        X = harmonic_design(len(y), K)
        beta, mu, ll = fit_poisson(X, y)
        fits[K] = (2 * X.shape[1] - 2 * ll, mu, X.shape[1])
    K_best = min(fits, key=lambda k: fits[k][0])
    aic, mu, p = fits[K_best]
    pearson = float(np.sum((y - mu) ** 2 / mu))
    return HazardCurve(
        density=mu / mu.sum(),
        K=K_best,
        aic=aic,
        aic_by_K={k: v[0] for k, v in fits.items()},
        dispersion=pearson / (len(y) - p),
    )


def read_hurdat2_landfalls(path, min_wind_kt=64,
                           lat_range=(24.4, 45.0), lon_range=(-98.0, -66.9)):
    """Landfall dates of hurricane-strength records from a HURDAT2 text file.

    Keeps rows with record identifier L and system status HU whose position is
    inside a latitude/longitude box. The default box is a rough outline of the
    continental US Atlantic and Gulf coasts; it also takes in some Bahamas and
    northern Mexico landfalls, so treat the result as approximate.
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7 or not parts[0].isdigit():
                continue
            date, _, ident, status, lat, lon, wind = parts[:7]
            if ident != "L" or status != "HU":
                continue
            lat_v = float(lat[:-1]) * (1 if lat.endswith("N") else -1)
            lon_v = float(lon[:-1]) * (-1 if lon.endswith("W") else 1)
            if int(wind) < min_wind_kt:
                continue
            if lat_range[0] <= lat_v <= lat_range[1] and lon_range[0] <= lon_v <= lon_range[1]:
                rows.append(pd.Timestamp(date))
    return pd.DatetimeIndex(rows)
