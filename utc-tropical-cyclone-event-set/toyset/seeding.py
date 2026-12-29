"""Genesis location and month for the fitted model."""
import numpy as np
from scipy.ndimage import gaussian_filter

from . import world as w


class GenesisModel:
    """Static genesis map from the record, rescaled by each state's SST and shear anomalies.

    Location follows the form of Eq. 1 in Loridan and Bruneau (2025):
    P_dyn = P_static * (1 + SST_anom / |SST|) / (1 + SHR_anom / |SHR|).
    This demo takes the denominators to be the record-mean fields and uses
    season-mean anomalies. Month follows the form of their Eq. 2 without the
    pressure term, which the synthetic world does not have.
    """

    def __init__(self, smooth_deg=2.0):
        self.smooth_deg = smooth_deg

    def fit(self, lon, lat, month, climate, record):
        i, j = w.cell_index(lon, lat)
        hist = np.zeros((w.NLAT, w.NLON))
        np.add.at(hist, (i, j), 1.0)
        dens = gaussian_filter(hist, self.smooth_deg) * w.OCEAN
        self.static = dens / dens.sum()
        self.p_hist = np.bincount(month, minlength=w.MONTHS) / len(month)
        self.sst_mean = climate.sst[record].mean(axis=(0, 1))
        self.shr_mean = climate.shr[record].mean(axis=(0, 1))
        self.region = self.static > 0.25 * self.static.max()
        return self

    def anomaly_factor(self, climate, season):
        sst_anom = climate.sst[season].mean(axis=0) - self.sst_mean
        shr_anom = climate.shr[season].mean(axis=0) - self.shr_mean
        return (1.0 + sst_anom / np.abs(self.sst_mean)) / (1.0 + shr_anom / np.abs(self.shr_mean))

    def location_density(self, climate, season, dynamic=True):
        dens = self.static * (np.clip(self.anomaly_factor(climate, season), 0.05, None) if dynamic else 1.0)
        return dens / dens.sum()

    def month_prob(self, climate, season):
        sst = climate.sst[season][:, self.region].mean(axis=1)
        shr = climate.shr[season][:, self.region].mean(axis=1)
        p_sst = sst / sst.sum()
        p_shr = (1.0 / shr) / (1.0 / shr).sum()
        p_clim = p_sst * p_shr ** 2
        return 0.5 * (self.p_hist + p_clim / p_clim.sum())

    def sample(self, climate, season, n, rng):
        dens = self.month_prob(climate, season)[:, None, None] * self.location_density(climate, season)
        return w.sample_from_density(dens, n, rng)
