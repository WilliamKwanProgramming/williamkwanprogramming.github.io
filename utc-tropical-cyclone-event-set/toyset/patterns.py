"""Principal component patterns of the climate fields and the connectors built from them."""
import numpy as np


class FieldPCA:
    """PCA of one monthly field after standardising each cell within each calendar month.

    A field is reconstructed as mean + sd * sum_i weight_i(t) * pattern_i, the
    form of Eq. A1 in Loridan and Bruneau (2025).
    """

    def __init__(self, n_modes=3):
        self.n_modes = n_modes

    def fit(self, field):
        self.mean = field.mean(axis=0)
        self.sd = field.std(axis=0) + 1e-9
        z = self._flat(field)
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        self.patterns = vt[: self.n_modes]
        self.explained = (s ** 2 / np.sum(s ** 2))[: self.n_modes]
        return self

    def _flat(self, field):
        z = (field - self.mean) / self.sd
        return z.reshape(-1, z.shape[-2] * z.shape[-1])

    def weights(self, field):
        """Weights of each mode, shape (season, month, mode)."""
        wts = self._flat(field) @ self.patterns.T
        return wts.reshape(field.shape[0], field.shape[1], self.n_modes)


def candidate_connectors(pcas, fields):
    """Season-mean weight of every retained mode of every field.

    Returns (names, matrix) with one row per season and one column per candidate.
    """
    names, cols = [], []
    for name, pca in pcas.items():
        wts = pca.weights(fields[name]).mean(axis=1)
        for i in range(pca.n_modes):
            names.append(f"{name}_pc{i + 1}")
            cols.append(wts[:, i])
    return names, np.column_stack(cols)


def pick_connectors(matrix, counts, k=2):
    """Greedy choice of k candidates by correlation with seasonal counts.

    The first pick has the largest absolute correlation with the counts. Each
    later pick has the largest absolute correlation with the residual of a
    least-squares fit on the picks so far, so two copies of the same signal
    are not both chosen.
    """
    y = counts - counts.mean()
    chosen = []
    resid = y.copy()
    for _ in range(k):
        r = np.array([abs(np.corrcoef(matrix[:, j], resid)[0, 1]) if j not in chosen else -1.0
                      for j in range(matrix.shape[1])])
        chosen.append(int(np.argmax(r)))
        A = np.column_stack([np.ones(len(y)), matrix[:, chosen]])
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return chosen
