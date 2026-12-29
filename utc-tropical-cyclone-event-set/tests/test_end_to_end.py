"""A reduced run of the whole demo, checked against the synthetic truth."""
import numpy as np
import pytest

from toyset import hazard, pipeline, world as w

N_RECORD, YEARS_MODEL, YEARS_TRUTH = 60, 20, 60


@pytest.fixture(scope="module")
def run():
    rng = np.random.default_rng(11)
    climate, latent = w.make_climate(N_RECORD + 15, rng)
    rec = np.arange(N_RECORD)
    record, counts = pipeline.true_event_set(climate, latent, rec, 1, rng, keep_tracks=True)
    model = pipeline.fit_model(climate, rec, record, counts[:, 0], rng)
    sim, sim_counts = model.event_set(climate, rec, YEARS_MODEL, rng)
    truth, truth_counts = pipeline.true_event_set(climate, latent, rec, YEARS_TRUTH, rng)
    return dict(climate=climate, latent=latent, model=model, sim=sim, sim_counts=sim_counts,
                truth=truth, truth_counts=truth_counts)


def test_same_seed_gives_the_same_event_set(run):
    seasons = np.arange(5)
    a, _ = run["model"].event_set(run["climate"], seasons, 3, np.random.default_rng(7))
    b, _ = run["model"].event_set(run["climate"], seasons, 3, np.random.default_rng(7))
    assert np.array_equal(a.max_wind, b.max_wind) and np.array_equal(a.lf_lon, b.lf_lon, equal_nan=True)


def test_rate_follows_the_climate_state_out_of_sample(run):
    hold = np.arange(N_RECORD, N_RECORD + 15)
    lam = run["model"].freq.rate_draws(run["model"].connectors(run["climate"], hold)).mean(axis=0)
    assert np.corrcoef(lam, run["latent"].rate[hold])[0, 1] > 0.8
    assert abs(run["sim_counts"].mean() / run["truth_counts"].mean() - 1.0) < 0.08


def test_decay_over_land_matches_the_truth(run):
    model = run["sim"].decay_sum / run["sim"].decay_n
    truth = run["truth"].decay_sum / run["truth"].decay_n
    assert np.all(np.diff(model[:10]) < 0)
    assert np.max(np.abs(model[:10] - truth[:10])) < 0.05


def test_return_levels_close_to_truth_inside_the_record_length(run):
    def maxima(storms, n_years):
        return hazard.annual_max(storms.year, storms.lf_wind, N_RECORD * n_years)

    periods = [2, 5, 10, 25]
    model = hazard.return_levels(maxima(run["sim"], YEARS_MODEL), periods)
    truth = hazard.return_levels(maxima(run["truth"], YEARS_TRUTH), periods)
    assert np.all(np.abs(model / truth - 1.0) < 0.06)
