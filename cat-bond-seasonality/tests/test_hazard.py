import numpy as np
import pandas as pd

from seasonrv import hazard, synthetic


def test_fit_recovers_known_harmonic_coefficients():
    rng = np.random.default_rng(0)
    X = hazard.harmonic_design(365, 2)
    beta_true = np.array([3.0, -1.2, -0.8, 0.3, 0.4])
    y = rng.poisson(np.exp(X @ beta_true)).astype(float)
    beta, mu, _ = hazard.fit_poisson(X, y)
    assert np.allclose(beta, beta_true, atol=0.06)
    assert np.isclose(mu.sum(), y.sum(), rtol=1e-6)


def test_fitted_density_is_close_to_simulating_density():
    rng = np.random.default_rng(1)
    events = synthetic.simulate_landfalls(rng, n_years=2000)
    curve = hazard.fit_hazard(hazard.bin_counts(events))
    assert np.isclose(curve.density.sum(), 1.0)
    assert np.all(curve.density > 0)
    assert np.abs(curve.density - synthetic.true_density()).sum() < 0.08
    assert curve.aic == min(curve.aic_by_K.values())


def test_phase_handles_leap_years():
    u = hazard.year_phase(pd.to_datetime(["2023-12-31", "2024-12-31", "2024-07-01", "2023-07-01"]))
    assert u[0] == 1.0 and u[1] == 1.0
    assert abs(u[2] - u[3]) < 1 / 365
    counts = hazard.bin_counts(pd.to_datetime(["2024-01-01", "2024-12-31", "2023-12-31"]))
    assert counts[0] == 1 and counts[-1] == 2 and counts.sum() == 3


def test_hurdat2_reader_keeps_only_hurricane_landfalls_in_box(tmp_path):
    # invented storms written in the HURDAT2 layout
    text = (
        "AL011900,            UNNAMED,      4,\n"
        "19000908, 0000,  , HU, 27.0N,  93.0W,  90,  950,\n"
        "19000909, 0200, L, HU, 29.1N,  95.1W, 120,  936,\n"
        "19000909, 1200,  , TS, 31.0N,  96.5W,  50,  980,\n"
        "19000912, 0600, L, TS, 44.0N,  69.0W,  40,  995,\n"
        "AL021900,            UNNAMED,      1,\n"
        "19001001, 1800, L, HU, 19.5N,  87.5W,  85,  970,\n"
    )
    path = tmp_path / "sample.txt"
    path.write_text(text)
    dates = hazard.read_hurdat2_landfalls(path)
    assert list(dates) == [pd.Timestamp("1900-09-09")]
