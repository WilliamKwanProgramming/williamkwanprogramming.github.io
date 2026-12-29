"""Synthetic basin: grid, coastline, monthly climate fields and the true storm process.

Everything here is invented for the demo. The "truth" kernel plays the role
that nature plays for a real event set: it produces the storm record the
statistical model is trained on, and it can be run for many more years than
the record holds so that the model's return-period curve can be checked.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

LON0, LON1 = 0.0, 60.0
LAT0, LAT1 = 0.0, 45.0
NLON, NLAT = 60, 45
MONTHS = 6
STEP_HOURS = 3
MAX_STEPS = 120
P_ENV = 1010.0  # constant environmental pressure, hPa
DEG_PER_MS = STEP_HOURS * 3.6 / 111.0  # degrees travelled per step at 1 m/s
MIN_DEFICIT = 1.0

LAT_C = LAT0 + 0.5 + np.arange(NLAT)
LON_C = LON0 + 0.5 + np.arange(NLON)
LON_G, LAT_G = np.meshgrid(LON_C, LAT_C)

MONTH_P = np.array([0.08, 0.17, 0.27, 0.25, 0.15, 0.08])
TRUE_LOG_RATE = (np.log(9.0), -0.30, 0.30)  # intercept, effect of index a, effect of index b


def coast_lat(lon):
    """Latitude of the single north coast at a given longitude."""
    return 31.0 + 2.0 * np.sin(2.0 * np.pi * np.asarray(lon) / 40.0)


def over_land(lon, lat):
    return np.asarray(lat) >= coast_lat(lon)


OCEAN = ~over_land(LON_G, LAT_G)


def cell_index(lon, lat):
    i = np.clip(np.floor(np.asarray(lat) - LAT0).astype(int), 0, NLAT - 1)
    j = np.clip(np.floor(np.asarray(lon) - LON0).astype(int), 0, NLON - 1)
    return i, j


@dataclass
class Climate:
    """Monthly fields, shape (season, month, lat, lon)."""

    sst: np.ndarray
    shr: np.ndarray
    su: np.ndarray
    sv: np.ndarray

    @property
    def n_seasons(self):
        return self.sst.shape[0]

    def at(self, season, month, lon, lat):
        i, j = cell_index(lon, lat)
        return (self.sst[season, month, i, j], self.shr[season, month, i, j],
                self.su[season, month, i, j], self.sv[season, month, i, j])


@dataclass
class Latent:
    """What the model is never shown: the two climate indices and the base fields."""

    a: np.ndarray
    b: np.ndarray
    sst_base: np.ndarray
    shr_base: np.ndarray

    @property
    def rate(self):
        c0, ca, cb = TRUE_LOG_RATE
        return np.exp(c0 + ca * self.a + cb * self.b)


def _smooth_noise(rng, shape, sigma, scale):
    z = rng.standard_normal(shape)
    z = gaussian_filter(z, sigma=(0,) * (len(shape) - 2) + (sigma, sigma))
    return scale * z / z.std()


def make_climate(n_seasons, rng):
    """Draw n_seasons climate states driven by two latent indices a and b.

    a raises shear over the genesis region and cools the east of the basin
    (fewer storms); b warms the genesis region and strengthens the easterly
    steering (more storms, tracks further west).
    """
    a = rng.standard_normal(n_seasons)
    b = rng.standard_normal(n_seasons)
    m = np.arange(MONTHS)
    seasonal = 0.8 * np.sin(np.pi * (m + 0.5) / MONTHS) - 0.4

    sst_base = 29.6 - 0.006 * (LAT_G - 8.0) ** 2 + seasonal[:, None, None]
    shr_base = np.broadcast_to(7.0 + 0.25 * np.abs(LAT_G - 14.0), (MONTHS, NLAT, NLON)).copy()

    pat_a = np.tanh((LON_G - 30.0) / 12.0) * np.exp(-(((LAT_G - 10.0) / 12.0) ** 2))
    pat_b = np.exp(-(((LAT_G - 16.0) / 10.0) ** 2) - ((LON_G - 40.0) / 20.0) ** 2)
    pat_shr = np.exp(-(((LAT_G - 14.0) / 9.0) ** 2))
    pat_ridge = np.exp(-(((LAT_G - 22.0) / 8.0) ** 2))
    pat_v = np.exp(-(((LON_G - 25.0) / 15.0) ** 2))

    shape = (n_seasons, MONTHS, NLAT, NLON)
    am = a[:, None, None, None] + 0.2 * rng.standard_normal((n_seasons, MONTHS, 1, 1))
    bm = b[:, None, None, None] + 0.2 * rng.standard_normal((n_seasons, MONTHS, 1, 1))

    sst = sst_base - 0.5 * am * pat_a + 0.6 * bm * pat_b + _smooth_noise(rng, shape, 4.0, 0.15)
    shr = shr_base + 2.2 * am * pat_shr + _smooth_noise(rng, shape, 4.0, 0.7)
    shr = np.clip(shr, 1.0, None)
    su = -5.5 + 0.26 * (LAT_G - 4.0) - 0.8 * bm * pat_ridge + _smooth_noise(rng, shape, 4.0, 0.5)
    sv = 1.5 + 0.03 * (LAT_G - 10.0) + 0.4 * am * pat_v + _smooth_noise(rng, shape, 4.0, 0.3)

    return Climate(sst, shr, su, sv), Latent(a, b, sst_base, shr_base)


def true_genesis_density(climate, latent, season):
    """True joint probability of genesis over (month, lat, lon) for one state."""
    static = np.exp(-(((LAT_G - 12.0) / 3.5) ** 2) - ((LON_G - 42.0) / 9.0) ** 2) * OCEAN
    sst_anom = climate.sst[season] - latent.sst_base
    shr_anom = climate.shr[season] - latent.shr_base
    dens = MONTH_P[:, None, None] * static * np.exp(0.10 * sst_anom - 0.12 * shr_anom)
    return dens / dens.sum()


def sample_from_density(dens, n, rng):
    """Draw n (month, lon, lat) points from a (month, lat, lon) probability array."""
    flat = rng.choice(dens.size, size=n, p=dens.ravel())
    m, i, j = np.unravel_index(flat, dens.shape)
    lon = LON0 + j + rng.random(n)
    lat = LAT0 + i + rng.random(n)
    return m, lon, lat


class TruthKernel:
    """The true storm physics of the synthetic world, one step at a time."""

    def genesis_deficit(self, sst, shr, rng):
        return 6.0 + rng.gamma(2.0, 2.0, size=len(sst))

    def alpha(self, f, rng):
        n = len(f["deficit"])
        return (6.0 + 0.5 * np.tanh(f["deficit"] / 50.0) - 0.5 * f["land"]
                + 0.12 * rng.standard_normal(n))

    def end_prob(self, f):
        weak = (f["deficit"] < 5.0) & (f["age"] > 8)
        p = 0.003 + 0.06 * weak
        p_land = 0.05 + 0.015 * f["land_steps"]
        return np.clip(np.where(f["land"] > 0, p_land, p), 0.0, 0.9)

    def step(self, f, rng):
        n = len(f["deficit"])
        dlon = (0.6 * f["prev_dlon"] + 0.4 * (DEG_PER_MS * f["su"] - 0.03)
                + 0.05 * rng.standard_normal(n))
        dlat = (0.6 * f["prev_dlat"] + 0.4 * (DEG_PER_MS * f["sv"] + 0.15)
                + 0.05 * rng.standard_normal(n))
        potential = np.clip(26.0 * (f["sst"] - 26.0), 0.0, 120.0) * np.exp(-f["shr"] / 12.0)
        burst = (rng.random(n) < 0.03) * rng.exponential(4.0, n)
        sea = (0.5 * f["prev_ddef"] + 0.5 * 0.04 * (potential - f["deficit"])
               + 0.8 * rng.standard_normal(n) + burst)
        land = -0.12 * f["deficit"] + 0.5 * rng.standard_normal(n)
        ddef = np.where(f["land"] > 0, land, sea)
        return dlat, dlon, ddef
