"""A linear programme that builds a book matched to the index on risk."""
import numpy as np
from scipy.optimize import linprog


def match_book(forecast, peril_idx, el, index_w, max_weight):
    """Weights that maximise the forecast return subject to three constraints:

    - each peril group has the index's weight,
    - the book's expected loss is at most the index's,
    - no bond exceeds max_weight.

    The peril constraints sum to one, so the book is fully invested.
    """
    forecast = np.asarray(forecast, dtype=float)
    n = forecast.size
    n_perils = int(peril_idx.max()) + 1
    a_eq = np.zeros((n_perils, n))
    a_eq[peril_idx, np.arange(n)] = 1.0
    b_eq = a_eq @ index_w
    res = linprog(
        -forecast,
        A_ub=el[None, :],
        b_ub=[float(el @ index_w)],
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, max_weight),
        method="highs",
    )
    if not res.success:
        raise ValueError(f"no feasible book: {res.message}")
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()
