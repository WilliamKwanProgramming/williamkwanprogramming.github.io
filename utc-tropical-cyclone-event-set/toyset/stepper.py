"""Stepwise storm loop shared by the truth process and the fitted model.

The loop owns positions, pressure deficit, land bookkeeping and termination.
A kernel supplies four things: the deficit at genesis, the wind-pressure
coefficient, the probability that a step is the last one, and the next
increments of latitude, longitude and deficit.
"""
from dataclasses import dataclass, field

import numpy as np

from . import world as w

DECAY_STEPS = 16


@dataclass
class StormSet:
    season: np.ndarray
    year: np.ndarray
    month: np.ndarray
    gen_lon: np.ndarray
    gen_lat: np.ndarray
    max_wind: np.ndarray
    n_steps: np.ndarray
    lf_wind: np.ndarray  # wind at the last point over water before the first landfall, NaN if none
    lf_lon: np.ndarray
    decay_sum: np.ndarray  # sum over landfalling storms of deficit / deficit at landfall, by steps on land
    decay_n: np.ndarray
    tracks: dict = field(default_factory=dict)
    fed: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.season)


def run_storms(climate, season, year, month, lon, lat, kernel, rng,
               keep_tracks=False, keep_features=False):
    """Advance storms from genesis until each one ends.

    season, year, month, lon, lat are per-storm arrays. year is only carried
    through so that annual statistics can be formed afterwards.
    """
    n = len(lon)
    season = np.asarray(season)
    month = np.asarray(month)
    lon = np.array(lon, dtype=float)
    lat = np.array(lat, dtype=float)
    gen_lon, gen_lat = lon.copy(), lat.copy()

    sst, shr, _, _ = climate.at(season, month, lon, lat)
    deficit = np.maximum(kernel.genesis_deficit(sst, shr, rng), w.MIN_DEFICIT)
    prev_dlat = np.zeros(n)
    prev_dlon = np.zeros(n)
    prev_ddef = np.zeros(n)
    land_steps = np.zeros(n)
    last_sea_wind = np.zeros(n)
    lf_wind = np.full(n, np.nan)
    lf_lon = np.full(n, np.nan)
    lf_deficit = np.full(n, np.nan)
    since_lf = np.full(n, -1)
    max_wind = np.zeros(n)
    n_steps = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    decay_sum = np.zeros(DECAY_STEPS)
    decay_n = np.zeros(DECAY_STEPS)
    track_rows, fed_rows = [], []

    for age in range(w.MAX_STEPS):
        ix = np.flatnonzero(alive)
        if ix.size == 0:
            break
        sst, shr, su, sv = climate.at(season[ix], month[ix], lon[ix], lat[ix])
        land = w.over_land(lon[ix], lat[ix]).astype(float)
        land_steps[ix] = np.where(land > 0, land_steps[ix] + 1, 0.0)
        f = {
            "deficit": deficit[ix], "prev_ddef": prev_ddef[ix],
            "prev_dlat": prev_dlat[ix], "prev_dlon": prev_dlon[ix],
            "sst": sst, "shr": shr, "su": su, "sv": sv,
            "land": land, "land_steps": land_steps[ix],
            "age": np.full(ix.size, float(age)),
        }
        wind = kernel.alpha(f, rng) * np.sqrt(deficit[ix])
        max_wind[ix] = np.maximum(max_wind[ix], wind)
        n_steps[ix] += 1

        first_land = (land > 0) & np.isnan(lf_wind[ix])
        hit = ix[first_land]
        lf_wind[hit] = last_sea_wind[hit]
        lf_lon[hit] = lon[hit]
        lf_deficit[hit] = deficit[hit]
        since_lf[hit] = 0
        sea = ix[land == 0]
        last_sea_wind[sea] = wind[land == 0]

        tracked = ix[since_lf[ix] >= 0]
        k = since_lf[tracked]
        ok = (k < DECAY_STEPS) & (w.over_land(lon[tracked], lat[tracked]))
        np.add.at(decay_sum, k[ok], deficit[tracked][ok] / lf_deficit[tracked][ok])
        np.add.at(decay_n, k[ok], 1.0)
        since_lf[tracked] += 1

        ended = rng.random(ix.size) < kernel.end_prob(f)
        dlat, dlon, ddef = kernel.step(f, rng)
        new_lon = lon[ix] + dlon
        new_lat = lat[ix] + dlat
        outside = ((new_lon < w.LON0) | (new_lon >= w.LON1)
                   | (new_lat < w.LAT0) | (new_lat >= w.LAT1))
        if keep_tracks:
            track_rows.append({
                "storm": ix, "age": np.full(ix.size, age), "lon": lon[ix].copy(),
                "lat": lat[ix].copy(), "deficit": deficit[ix].copy(), "wind": wind,
                "left_domain": outside & ~ended,
            })
        if keep_features:
            fed_rows.append({**{k_: v.copy() for k_, v in f.items()}, "storm": ix})

        go = ~ended & ~outside
        g = ix[go]
        lon[g], lat[g] = new_lon[go], new_lat[go]
        deficit[g] = np.maximum(deficit[g] + ddef[go], w.MIN_DEFICIT)
        prev_dlat[g], prev_dlon[g], prev_ddef[g] = dlat[go], dlon[go], ddef[go]
        alive[ix[~go]] = False

    def stack(rows):
        return {k_: np.concatenate([r[k_] for r in rows]) for k_ in rows[0]} if rows else {}

    return StormSet(season, np.asarray(year), month, gen_lon, gen_lat, max_wind, n_steps,
                    lf_wind, lf_lon, decay_sum, decay_n, stack(track_rows), stack(fed_rows))


def training_table(tracks, season, month, climate):
    """Build model features and targets from a track record.

    Only what a best-track archive would hold is used: position, pressure
    deficit and wind at each time, plus a flag for storms that left the
    domain. Increments are differences between consecutive points.
    """
    order = np.lexsort((tracks["age"], tracks["storm"]))
    t = {k: v[order] for k, v in tracks.items()}
    storm = t["storm"]
    same_next = np.r_[storm[1:] == storm[:-1], False]
    same_prev = np.r_[False, storm[1:] == storm[:-1]]

    def diff_next(x):
        d = np.r_[x[1:] - x[:-1], 0.0]
        return np.where(same_next, d, np.nan)

    dlat, dlon, ddef = diff_next(t["lat"]), diff_next(t["lon"]), diff_next(t["deficit"])

    def lag(x):
        return np.where(same_prev, np.r_[0.0, x[:-1]], 0.0)

    sst, shr, su, sv = climate.at(season[storm], month[storm], t["lon"], t["lat"])
    land = w.over_land(t["lon"], t["lat"]).astype(float)
    land_steps = np.zeros(len(storm))
    for i in range(len(storm)):
        if land[i] > 0:
            land_steps[i] = 1.0 + (land_steps[i - 1] if same_prev[i] else 0.0)
    is_last = ~same_next
    return {
        "storm": storm, "deficit": t["deficit"], "prev_ddef": lag(ddef),
        "prev_dlat": lag(dlat), "prev_dlon": lag(dlon),
        "sst": sst, "shr": shr, "su": su, "sv": sv, "land": land,
        "land_steps": land_steps, "age": t["age"].astype(float),
        "dlat": dlat, "dlon": dlon, "ddef": ddef,
        "alpha": t["wind"] / np.sqrt(t["deficit"]),
        "ended": (is_last & ~t["left_domain"] & (t["age"] < w.MAX_STEPS - 1)).astype(int),
        "has_next": same_next,
    }
