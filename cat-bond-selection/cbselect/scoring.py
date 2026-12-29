"""Active-return metrics, the score of a purchase and paired comparisons."""
import numpy as np
import pandas as pd


def active_metrics(active):
    """Summary of a sample of active returns (book minus index)."""
    active = np.asarray(active, dtype=float)
    mean = active.mean()
    te = active.std()
    tail = np.sort(active)[: max(1, active.size // 100)]
    return {
        "mean": mean,
        "te": te,
        "ir": mean / te if te > 0 else np.nan,
        "p_beat": float((active > 0).mean()),
        "q05": float(np.quantile(active, 0.05)),
        "tail_1pct": float(tail.mean()),
    }


def delta_ir(mean_a, var_a, mean_x, var_x, cov_ax, delta):
    """Change in information ratio from moving a share delta of NAV out of
    cash into an asset with excess return x.

    The new active return is A + delta * x, so its mean and variance follow
    from the moments of A and x and their covariance.
    """
    new_mean = mean_a + delta * mean_x
    new_var = var_a + 2.0 * delta * cov_ax + delta**2 * var_x
    # A book with no tracking error has no information ratio; the result is nan.
    with np.errstate(divide="ignore", invalid="ignore"):
        return new_mean / np.sqrt(new_var) - mean_a / np.sqrt(var_a)


def prob_greater(a, b):
    """Share of paired draws in which a exceeds b; exact ties count half."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return (a > b).mean(axis=0) + 0.5 * (a == b).mean(axis=0)


def rank_options(scores, names, kinds, candidate="NEW-ISSUE", slice_name="INDEX-SLICE"):
    """Rank options by median score across draws.

    scores is (D, K): one row per parameter draw, one column per option.
    Every column was computed on the same random numbers, so comparing two
    columns draw by draw removes the noise they share.
    """
    names = list(names)
    cand = scores[:, names.index(candidate)][:, None]
    slc = scores[:, names.index(slice_name)][:, None]
    table = pd.DataFrame(
        {
            "option": names,
            "kind": list(kinds),
            "median_score": np.median(scores, axis=0),
            "score_low": np.quantile(scores, 0.10, axis=0),
            "score_high": np.quantile(scores, 0.90, axis=0),
            "p_beats_cash": prob_greater(scores, 0.0),
            "p_beats_slice": prob_greater(scores, slc),
            "p_beats_candidate": prob_greater(scores, cand),
        }
    )
    table = table.sort_values("median_score", ascending=False, kind="stable")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)
