"""Run the synthetic demo end to end and write figures and a results summary.

    python run_demo.py

All numbers written by this script describe the synthetic world in
toyset/world.py. None of them is a result of the original project.
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from toyset import hazard, pipeline, world as w
from toyset.stepper import training_table

SEED = 20250826
N_RECORD = 60       # seasons in the synthetic record, used for all fitting
N_HOLDOUT = 20      # further states never used in fitting
YEARS_MODEL = 60    # stochastic years per state from the fitted model
YEARS_TRUTH = 200   # stochastic years per state from the true process
GATE = (15.0, 35.0)  # coast segment, degrees of longitude
PERIODS = [2, 5, 10, 25, 50, 100, 200]
HERE = Path(__file__).parent


def gate_maxima(storms, n_years):
    inside = (storms.lf_lon >= GATE[0]) & (storms.lf_lon < GATE[1])
    return hazard.annual_max(storms.year, np.where(inside, storms.lf_wind, np.nan), n_years)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    climate, latent = w.make_climate(N_RECORD + N_HOLDOUT, rng)
    rec = np.arange(N_RECORD)
    hold = np.arange(N_RECORD, N_RECORD + N_HOLDOUT)

    record, rec_counts = pipeline.true_event_set(climate, latent, rec, 1, rng, keep_tracks=True)
    rec_counts = rec_counts[:, 0]
    model = pipeline.fit_model(climate, rec, record, rec_counts, rng, seed=SEED % 1000)
    sim, sim_counts = model.event_set(climate, rec, YEARS_MODEL, rng)
    truth, truth_counts = pipeline.true_event_set(climate, latent, rec, YEARS_TRUTH, rng)
    out = {"label": "synthetic demo; separate from the results of the original project", "seed": SEED,
           "record_seasons": N_RECORD, "record_storms": len(record),
           "model_years": N_RECORD * YEARS_MODEL, "model_storms": len(sim),
           "truth_years": N_RECORD * YEARS_TRUTH, "truth_storms": len(truth)}

    # Climate patterns and connectors
    conn = model.connectors(climate)
    chosen = [model.names[c] for c in model.chosen]
    out["connectors"] = {
        "chosen": chosen,
        "explained_variance": {k: v.explained.round(3).tolist() for k, v in model.pcas.items()},
        "corr_with_latent_a": [round(float(np.corrcoef(conn[rec, i], latent.a[rec])[0, 1]), 2)
                               for i in range(conn.shape[1])],
        "corr_with_latent_b": [round(float(np.corrcoef(conn[rec, i], latent.b[rec])[0, 1]), 2)
                               for i in range(conn.shape[1])],
    }

    # Frequency
    d = model.freq.draws
    lam = model.freq.rate_draws(conn)
    lam_mean = lam.mean(axis=0)
    pred = model.freq.predictive_counts(conn[hold], 4000, rng)
    obs_hold = rng.poisson(latent.rate[hold][:, None], size=(N_HOLDOUT, 200))
    cover = {}
    for level in (50, 90):
        lo, hi = np.percentile(pred, [50 - level / 2, 50 + level / 2], axis=1)
        cover[level] = float(np.mean((obs_hold >= lo[:, None]) & (obs_hold <= hi[:, None])))
    const_rmse = float(np.sqrt(np.mean((rec_counts.mean() - latent.rate[hold]) ** 2)))
    out["frequency"] = {
        "coef_mean": d.mean(axis=0).round(3).tolist(),
        "coef_p05": np.percentile(d, 5, axis=0).round(3).tolist(),
        "coef_p95": np.percentile(d, 95, axis=0).round(3).tolist(),
        "rhat_max": round(float(model.freq.rhat.max()), 4),
        "acceptance": round(model.freq.accept, 3),
        "record_corr_rate_vs_counts": round(float(np.corrcoef(lam_mean[rec], rec_counts)[0, 1]), 3),
        "holdout_corr_rate_vs_true_rate": round(float(np.corrcoef(lam_mean[hold], latent.rate[hold])[0, 1]), 3),
        "holdout_rmse_rate": round(float(np.sqrt(np.mean((lam_mean[hold] - latent.rate[hold]) ** 2))), 2),
        "holdout_rmse_constant_rate": round(const_rmse, 2),
        "holdout_coverage_50": round(cover[50], 3), "holdout_coverage_90": round(cover[90], 3),
        "mean_storms_per_year": {"record": round(float(rec_counts.mean()), 2),
                                 "model": round(float(sim_counts.mean()), 2),
                                 "truth": round(float(truth_counts.mean()), 2)},
    }

    # Genesis: probability the maps give to genesis cells of held-out true storms
    gains = []
    for s in hold:
        _, x, y = w.sample_from_density(w.true_genesis_density(climate, latent, s), 300, rng)
        i, j = w.cell_index(x, y)
        gains.append(model.genesis.location_density(climate, s)[i, j].mean()
                     / model.genesis.location_density(climate, s, dynamic=False)[i, j].mean())
    out["genesis"] = {"holdout_gain_dynamic_over_static_pct": round(100 * (float(np.mean(gains)) - 1), 1)}

    # Storm behaviour
    q = [0.5, 0.9, 0.99]
    out["storms"] = {
        "mean_steps": {"truth": round(float(truth.n_steps.mean()), 1), "model": round(float(sim.n_steps.mean()), 1)},
        "landfall_fraction": {"truth": round(float(np.mean(~np.isnan(truth.lf_wind))), 3),
                              "model": round(float(np.mean(~np.isnan(sim.lf_wind))), 3)},
        "lifetime_max_wind_q50_q90_q99": {"truth": np.quantile(truth.max_wind, q).round(1).tolist(),
                                          "model": np.quantile(sim.max_wind, q).round(1).tolist()},
    }
    decay_truth = truth.decay_sum / truth.decay_n
    decay_model = sim.decay_sum / sim.decay_n
    out["decay_after_landfall"] = {
        "hours": (w.STEP_HOURS * np.arange(len(decay_truth))).tolist(),
        "deficit_fraction_truth": decay_truth.round(3).tolist(),
        "deficit_fraction_model": decay_model.round(3).tolist(),
    }

    # Return periods of landfall wind on the coast segment
    m_truth = gate_maxima(truth, N_RECORD * YEARS_TRUTH)
    m_model = gate_maxima(sim, N_RECORD * YEARS_MODEL)
    m_record = gate_maxima(record, N_RECORD)
    lev_truth = hazard.return_levels(m_truth, PERIODS)
    lev_model = hazard.return_levels(m_model, PERIODS)
    boot = np.array([hazard.return_levels(rng.choice(m_model, len(m_model)), PERIODS) for _ in range(300)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    env_lo, env_hi = hazard.record_envelope(m_model.reshape(N_RECORD, YEARS_MODEL), 2500, rng)
    rp_rec, v_rec = hazard.plotting_points(m_record)
    inside = (v_rec >= env_lo) & (v_rec <= env_hi)
    out["return_period"] = {
        "gate_lon": GATE, "periods_years": PERIODS,
        "truth_ms": lev_truth.round(1).tolist(), "model_ms": lev_model.round(1).tolist(),
        "model_p05_ms": lo.round(1).tolist(), "model_p95_ms": hi.round(1).tolist(),
        "model_over_truth": (lev_model / lev_truth).round(3).tolist(),
        "record_points_inside_envelope_pct": round(100 * float(inside.mean()), 1),
    }

    # Where the fitted pressure model departs from the truth: mean deficit change per
    # step over sea, by deficit band, on a fresh sample of true tracks
    probe, _ = pipeline.true_event_set(climate, latent, rec, 20, rng, keep_tracks=True)
    tab = training_table(probe.tracks, probe.season, probe.month, climate)
    record_deficit = record.tracks["deficit"]
    bands, truth_kernel = [], w.TruthKernel()
    for lo_, hi_ in ((0, 40), (40, 75), (75, 1000)):
        rows = (tab["land"] == 0) & tab["has_next"] & (tab["deficit"] >= lo_) & (tab["deficit"] < hi_)
        f = {k: v[rows] for k, v in tab.items()}
        bands.append({
            "deficit_hpa": [lo_, hi_ if hi_ < 1000 else None],
            "record_rows": int(((record_deficit >= lo_) & (record_deficit < hi_)).sum()),
            "truth_mean_change": round(float(np.mean([truth_kernel.step(f, rng)[2].mean() for _ in range(5)])), 3),
            "model_mean_change": round(float(np.mean([model.kernel.step(f, rng)[2].mean() for _ in range(5)])), 3),
        })
    out["deficit_change_by_band"] = bands

    out["runtime_seconds"] = round(time.time() - t0, 1)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    tag = "synthetic data"
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].scatter(latent.rate[rec], lam_mean[rec], s=14, label="record states")
    ax[0].scatter(latent.rate[hold], lam_mean[hold], s=22, marker="s", label="held-out states")
    lim = [0, max(latent.rate.max(), lam_mean.max()) * 1.05]
    ax[0].plot(lim, lim, color="0.5", lw=0.8)
    ax[0].set(xlabel="true expected storms per season", ylabel="posterior mean rate",
              title=f"Frequency model ({tag})")
    ax[0].legend(frameon=False)
    ax[1].plot(rec, rec_counts, color="k", lw=1, label="record counts")
    p5, p95 = np.percentile(sim_counts, [5, 95], axis=1)
    ax[1].fill_between(rec, p5, p95, alpha=0.3, label="model 5 to 95%")
    ax[1].plot(rec, sim_counts.mean(axis=1), label="model mean")
    ax[1].set(xlabel="record season", ylabel="storms", title="Counts by climate state")
    ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(HERE / "figures" / "frequency.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    demo_rng = np.random.default_rng(SEED + 1)
    s0 = np.repeat(rec[:40], 1)
    for a_, kern, name in ((ax[0], w.TruthKernel(), "true process"), (ax[1], model.kernel, "fitted model")):
        m_, x_, y_ = w.sample_from_density(w.true_genesis_density(climate, latent, 0), len(s0), demo_rng)
        st = pipeline.run_storms(climate, s0, s0, m_, x_, y_, kern, demo_rng, keep_tracks=True)
        for k in range(len(s0)):
            sel = st.tracks["storm"] == k
            a_.plot(st.tracks["lon"][sel], st.tracks["lat"][sel], lw=0.7)
        xs = np.linspace(w.LON0, w.LON1, 200)
        a_.fill_between(xs, w.coast_lat(xs), w.LAT1, color="0.85")
        xg = np.linspace(*GATE, 50)
        a_.plot(xg, w.coast_lat(xg), color="C3", lw=3)
        a_.set(xlim=(w.LON0, w.LON1), ylim=(w.LAT0, w.LAT1), xlabel="longitude",
               title=f"40 tracks, {name} ({tag})")
    ax[1].text(GATE[0], w.coast_lat(GATE[0]) + 9, "coast segment in red", fontsize=8)
    ax[0].set_ylabel("latitude")
    fig.tight_layout(); fig.savefig(HERE / "figures" / "tracks.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    hrs = w.STEP_HOURS * np.arange(len(decay_truth))
    ax.plot(hrs, decay_truth, "k-", label="true process")
    ax.plot(hrs, decay_model, "o", ms=4, label="fitted model")
    ax.set(xlabel="hours since landfall", ylabel="pressure deficit / deficit at landfall",
           title=f"Decay over land ({tag})")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(HERE / "figures" / "decay.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    t_grid = np.geomspace(1.5, 300, 60)
    ax.plot(t_grid, hazard.return_levels(m_truth, t_grid), "k-", label=f"true process, {len(m_truth)} years")
    ax.plot(t_grid, hazard.return_levels(m_model, t_grid), "C0-", label=f"fitted model, {len(m_model)} years")
    ax.fill_between(rp_rec, env_lo, env_hi, color="C0", alpha=0.2,
                    label=f"range of {N_RECORD}-year histories from the model")
    ax.plot(rp_rec, v_rec, "o", ms=3, color="C3", label=f"{N_RECORD}-season record")
    ax.set(xscale="log", xlim=(1.5, 300), ylim=(20, None), xlabel="return period (years)",
           ylabel="landfall wind on the coast segment (m/s)", title=f"Return-period curve ({tag})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "figures" / "return_period.png", dpi=130); plt.close(fig)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
