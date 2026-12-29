import numpy as np

from toyset import hazard, world as w
from toyset.counts import fit_poisson
from toyset.forests import SamplingForest
from toyset.patterns import FieldPCA
from toyset.stepper import run_storms, training_table


def test_forest_samples_follow_the_conditional_distribution():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 6000)
    y = 2.0 * x + (0.2 + 0.8 * x) * rng.standard_normal(6000)
    qrf = SamplingForest(n_trees=30, min_leaf=20, seed=0).fit(x[:, None], y)

    # a single query point reaches only a few dozen distinct training targets,
    # so moments are compared over narrow bands of the feature
    for lo, hi in ((0.15, 0.25), (0.75, 0.85)):
        xq = rng.uniform(lo, hi, 8000)
        draws = qrf.sample(xq[:, None], rng)
        ref = y[(x > lo) & (x < hi)]
        assert abs(draws.mean() - ref.mean()) < 0.05
        assert abs(draws.std() / ref.std() - 1.0) < 0.08

    xt = rng.uniform(0.05, 0.95, 400)
    yt = 2.0 * xt + (0.2 + 0.8 * xt) * rng.standard_normal(400)
    q = qrf.quantile(xt[:, None], [0.05, 0.95])
    cover = np.mean((yt >= q[:, 0]) & (yt <= q[:, 1]))
    assert 0.84 < cover < 0.96


def test_poisson_posterior_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((300, 2))
    truth = np.array([2.0, 0.4, -0.3])
    y = rng.poisson(np.exp(truth[0] + z @ truth[1:]))
    fit = fit_poisson(z, y, rng)
    assert fit.rhat.max() < 1.05
    # slopes are reported per standard deviation of the connector
    scaled = np.r_[truth[0] + z.mean(axis=0) @ truth[1:], truth[1:] * z.std(axis=0)]
    lo, hi = np.percentile(fit.draws, [0.5, 99.5], axis=0)
    assert np.all((scaled > lo) & (scaled < hi))
    assert np.all(fit.draws.std(axis=0) < 0.05)


def test_pca_recovers_a_planted_pattern_and_reconstructs_the_field():
    rng = np.random.default_rng(2)
    index = rng.standard_normal((40, 6))
    pattern = np.sin(w.LAT_G / 7.0) * np.cos(w.LON_G / 9.0)
    field = 20.0 + index[:, :, None, None] * pattern + 0.3 * rng.standard_normal((40, 6, w.NLAT, w.NLON))
    pca = FieldPCA(n_modes=3).fit(field)
    w1 = pca.weights(field)[:, :, 0]
    assert abs(np.corrcoef(w1.ravel(), index.ravel())[0, 1]) > 0.98

    full = FieldPCA(n_modes=240).fit(field)
    wts = full.weights(field).reshape(240, -1)
    rebuilt = full.mean + full.sd * (wts @ full.patterns).reshape(field.shape)
    assert np.allclose(rebuilt, field, atol=1e-8)


def test_training_features_match_what_the_loop_feeds_the_kernel():
    rng = np.random.default_rng(3)
    climate, latent = w.make_climate(3, rng)
    n = 60
    season = rng.integers(3, size=n)
    month, lon, lat = w.sample_from_density(w.true_genesis_density(climate, latent, 0), n, rng)
    storms = run_storms(climate, season, season, month, lon, lat, w.TruthKernel(), rng,
                        keep_tracks=True, keep_features=True)
    table = training_table(storms.tracks, storms.season, storms.month, climate)
    order = np.lexsort((storms.fed["age"], storms.fed["storm"]))
    for key in ("deficit", "prev_ddef", "prev_dlat", "prev_dlon", "sst", "shr", "su", "sv",
                "land", "land_steps", "age"):
        assert np.allclose(table[key], storms.fed[key][order], atol=1e-9), key
    assert table["ended"].sum() + storms.tracks["left_domain"].sum() <= n
    assert storms.tracks["lat"].min() >= w.LAT0 and storms.tracks["lat"].max() < w.LAT1


def test_return_levels_and_record_envelope():
    rng = np.random.default_rng(4)
    maxima = rng.exponential(10.0, 200000)
    levels = hazard.return_levels(maxima, [10, 100])
    assert np.allclose(levels, 10.0 * np.log([10, 100]), rtol=0.03)

    year = np.array([0, 0, 2, 2, 2])
    assert hazard.annual_max(year, np.array([3.0, 5.0, np.nan, 1.0, 4.0]), 4).tolist() == [5, 0, 4, 0]
    rp, v = hazard.plotting_points(np.array([1.0, 3.0, 2.0]))
    assert rp.tolist() == [4.0, 2.0, 4.0 / 3.0] and v.tolist() == [3.0, 2.0, 1.0]

    by_state = rng.exponential(10.0, (30, 50))
    lo, hi = hazard.record_envelope(by_state, 500, rng)
    assert np.all(lo <= hi) and hi[0] <= by_state.max() and lo[-1] >= by_state.min()
