"""The steps of the demo in order: record, fit, simulate."""
from dataclasses import dataclass

import numpy as np

from . import world as w
from .counts import fit_poisson
from .forests import FittedKernel
from .patterns import FieldPCA, candidate_connectors, pick_connectors
from .seeding import GenesisModel
from .stepper import run_storms, training_table


def true_event_set(climate, latent, seasons, n_years, rng, keep_tracks=False):
    """Run the true process for n_years stochastic years under each listed state."""
    seasons = np.asarray(seasons)
    counts = rng.poisson(latent.rate[seasons][:, None], size=(len(seasons), n_years))
    season, year, month, lon, lat = [], [], [], [], []
    for s_pos, s in enumerate(seasons):
        n = int(counts[s_pos].sum())
        m, x, y = w.sample_from_density(w.true_genesis_density(climate, latent, s), n, rng)
        season.append(np.full(n, s))
        year.append(s_pos * n_years + np.repeat(np.arange(n_years), counts[s_pos]))
        month.append(m), lon.append(x), lat.append(y)
    cat = np.concatenate
    storms = run_storms(climate, cat(season), cat(year), cat(month), cat(lon), cat(lat),
                        w.TruthKernel(), rng, keep_tracks=keep_tracks)
    return storms, counts


@dataclass
class FittedModel:
    pcas: dict
    names: list
    chosen: list
    freq: object
    genesis: GenesisModel
    kernel: FittedKernel

    def connectors(self, climate, seasons=None):
        fields = {"sst": climate.sst, "shr": climate.shr}
        _, mat = candidate_connectors(self.pcas, fields)
        mat = mat[:, self.chosen]
        return mat if seasons is None else mat[np.asarray(seasons)]

    def event_set(self, climate, seasons, n_years, rng):
        seasons = np.asarray(seasons)
        counts = self.freq.predictive_counts(self.connectors(climate, seasons), n_years, rng)
        season, year, month, lon, lat = [], [], [], [], []
        for s_pos, s in enumerate(seasons):
            n = int(counts[s_pos].sum())
            m, x, y = self.genesis.sample(climate, s, n, rng)
            season.append(np.full(n, s))
            year.append(s_pos * n_years + np.repeat(np.arange(n_years), counts[s_pos]))
            month.append(m), lon.append(x), lat.append(y)
        cat = np.concatenate
        storms = run_storms(climate, cat(season), cat(year), cat(month), cat(lon), cat(lat),
                            self.kernel, rng)
        return storms, counts


def fit_model(climate, record_seasons, record, record_counts, rng, n_connectors=2, seed=0):
    """Fit every component from the record seasons only."""
    rec = np.asarray(record_seasons)
    pcas = {"sst": FieldPCA().fit(climate.sst[rec]), "shr": FieldPCA().fit(climate.shr[rec])}
    names, mat = candidate_connectors(pcas, {"sst": climate.sst[rec], "shr": climate.shr[rec]})
    chosen = pick_connectors(mat, record_counts, n_connectors)
    freq = fit_poisson(mat[:, chosen], record_counts, rng)

    genesis = GenesisModel().fit(record.gen_lon, record.gen_lat, record.month, climate, rec)
    table = training_table(record.tracks, record.season, record.month, climate)
    kernel = FittedKernel(seed=seed).fit(table)
    return FittedModel(pcas, names, chosen, freq, genesis, kernel)
