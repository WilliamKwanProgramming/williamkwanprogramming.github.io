"""Prediction ranges and a clustered comparison of two valuation variants."""

import numpy as np
import pandas as pd


def conformal_halfwidth(scores, level=0.9):
    """Split-conformal quantile of absolute scores with the finite-sample correction."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    rank = int(np.ceil((n + 1) * level))
    return np.inf if rank > n else float(s[rank - 1])


def coverage(scores, halfwidth):
    return float(np.mean(np.asarray(scores) <= halfwidth))


def grouped_bootstrap_mean(values, clusters, rng, n_boot=5000, ci=0.95):
    """Mean of values with a percentile interval from resampling whole clusters."""
    g = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)})
    agg = g.groupby("c")["v"].agg(["sum", "count"]).to_numpy()
    n = len(agg)
    pick = rng.integers(0, n, size=(n_boot, n))
    draws = agg[pick, 0].sum(axis=1) / agg[pick, 1].sum(axis=1)
    lo, hi = np.quantile(draws, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {
        "mean": float(g["v"].mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_rows": int(len(g)),
        "n_clusters": int(n),
        "draws": draws,
    }


def abs_error_gain(actual, baseline, candidate):
    """Row-wise |actual - baseline| - |actual - candidate|. Positive favours the candidate."""
    actual = np.asarray(actual, float)
    return np.abs(actual - np.asarray(baseline, float)) - np.abs(actual - np.asarray(candidate, float))
