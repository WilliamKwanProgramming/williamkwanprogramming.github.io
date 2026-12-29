"""Quantile regression forest sampling on top of scikit-learn, and the fitted storm kernel.

A quantile regression forest (Meinshausen 2006) keeps the training targets
that fall in each leaf. The conditional distribution at a query point is the
set of targets in the leaves the point reaches, each weighted by one over the
leaf size and averaged over trees. Drawing one tree at random and then one
training target from the reached leaf is a draw from that distribution.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


class SamplingForest:
    def __init__(self, n_trees=30, min_leaf=10, seed=0):
        self.rf = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=min_leaf,
                                        max_features=1.0, random_state=seed, n_jobs=1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=float)
        self.rf.fit(X, self.y)
        self._order, self._start, self._count = [], [], []
        for est in self.rf.estimators_:
            leaf = est.apply(X)
            count = np.bincount(leaf, minlength=est.tree_.node_count)
            self._order.append(np.argsort(leaf, kind="stable"))
            self._start.append(np.cumsum(count) - count)
            self._count.append(count)
        return self

    def sample(self, X, rng):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        out = np.empty(n)
        tree = rng.integers(len(self.rf.estimators_), size=n)
        u = rng.random(n)
        for t in np.unique(tree):
            rows = np.flatnonzero(tree == t)
            leaf = self.rf.estimators_[t].apply(X[rows])
            pick = self._start[t][leaf] + (u[rows] * self._count[t][leaf]).astype(int)
            out[rows] = self.y[self._order[t][pick]]
        return out

    def quantile(self, X, q):
        """Weighted quantiles from the full forest weights. Slow; meant for checks."""
        X = np.asarray(X, dtype=np.float32)
        q = np.atleast_1d(q)
        out = np.empty((len(X), len(q)))
        leaves = [est.apply(X) for est in self.rf.estimators_]
        for i in range(len(X)):
            idx, wts = [], []
            for t, leaf in enumerate(leaves):
                s, c = self._start[t][leaf[i]], self._count[t][leaf[i]]
                idx.append(self._order[t][s:s + c])
                wts.append(np.full(c, 1.0 / c))
            idx, wts = np.concatenate(idx), np.concatenate(wts)
            o = np.argsort(self.y[idx])
            cdf = np.cumsum(wts[o]) / wts.sum()
            out[i] = self.y[idx][o][np.minimum(np.searchsorted(cdf, q), len(o) - 1)]
        return out


TRACK_X = ("prev_dlat", "prev_dlon", "su", "sv")
DEFICIT_X = ("deficit", "prev_ddef", "sst", "shr", "land", "land_steps")
ALPHA_X = ("deficit", "land")
END_X = ("deficit", "sst", "shr", "land", "land_steps", "age")


def _cols(f, names):
    return np.column_stack([f[k] for k in names])


class FittedKernel:
    """Storm kernel fitted to a track record. Same interface as world.TruthKernel."""

    def __init__(self, n_trees=30, min_leaf=10, seed=0):
        self.n_trees, self.min_leaf, self.seed = n_trees, min_leaf, seed

    def _qrf(self, k):
        return SamplingForest(self.n_trees, self.min_leaf, self.seed + k)

    def fit(self, table):
        first = table["age"] == 0
        nxt = table["has_next"]
        self.gen = self._qrf(0).fit(_cols(table, ("sst", "shr"))[first], table["deficit"][first])
        self.dlat = self._qrf(1).fit(_cols(table, TRACK_X)[nxt], table["dlat"][nxt])
        self.dlon = self._qrf(2).fit(_cols(table, TRACK_X)[nxt], table["dlon"][nxt])
        self.ddef = self._qrf(3).fit(_cols(table, DEFICIT_X)[nxt], table["ddef"][nxt])
        self.alph = self._qrf(4).fit(_cols(table, ALPHA_X), table["alpha"])
        self.end = RandomForestClassifier(n_estimators=self.n_trees, min_samples_leaf=25,
                                          random_state=self.seed + 5, n_jobs=1)
        self.end.fit(_cols(table, END_X).astype(np.float32), table["ended"])
        return self

    def genesis_deficit(self, sst, shr, rng):
        return self.gen.sample(np.column_stack([sst, shr]), rng)

    def alpha(self, f, rng):
        return self.alph.sample(_cols(f, ALPHA_X), rng)

    def end_prob(self, f):
        return self.end.predict_proba(_cols(f, END_X).astype(np.float32))[:, 1]

    def step(self, f, rng):
        xt = _cols(f, TRACK_X)
        return (self.dlat.sample(xt, rng), self.dlon.sample(xt, rng),
                self.ddef.sample(_cols(f, DEFICIT_X), rng))
