"""Bayesian Poisson regression of seasonal storm counts on climate connectors.

n_k ~ Poisson(lambda_k), log lambda_k = b0 + sum_i b_i z_i(k), with independent
normal priors. The posterior is sampled with random-walk Metropolis using a
proposal shaped by the curvature at the posterior mode.
"""
from dataclasses import dataclass

import numpy as np

PRIOR_SD_INTERCEPT = 2.0
PRIOR_SD_SLOPE = 1.0


@dataclass
class PoissonFit:
    draws: np.ndarray  # (n_draws, 1 + n_connectors)
    rhat: np.ndarray
    z_mean: np.ndarray
    z_sd: np.ndarray
    accept: float

    def design(self, connectors):
        z = (np.atleast_2d(connectors) - self.z_mean) / self.z_sd
        return np.column_stack([np.ones(len(z)), z])

    def rate_draws(self, connectors):
        """Posterior draws of lambda, shape (n_draws, n_states)."""
        return np.exp(self.draws @ self.design(connectors).T)

    def predictive_counts(self, connectors, n_years, rng):
        """Posterior predictive counts, shape (n_states, n_years).

        Each stochastic year uses its own posterior draw, so parameter
        uncertainty is carried into the counts.
        """
        X = self.design(connectors)
        pick = rng.integers(len(self.draws), size=(len(X), n_years))
        lam = np.exp(np.einsum("sk,syk->sy", X, self.draws[pick]))
        return rng.poisson(lam)


def _log_post(theta, X, y, mu0):
    eta = X @ theta
    prior = (-0.5 * ((theta[0] - mu0) / PRIOR_SD_INTERCEPT) ** 2
             - 0.5 * np.sum((theta[1:] / PRIOR_SD_SLOPE) ** 2))
    return np.sum(y * eta - np.exp(eta)) + prior


def _mode(X, y, mu0):
    prec = np.diag(np.r_[1 / PRIOR_SD_INTERCEPT ** 2, np.full(X.shape[1] - 1, 1 / PRIOR_SD_SLOPE ** 2)])
    theta = np.r_[mu0, np.zeros(X.shape[1] - 1)]
    for _ in range(50):
        lam = np.exp(X @ theta)
        grad = X.T @ (y - lam) - prec @ (theta - np.r_[mu0, np.zeros(X.shape[1] - 1)])
        hess = X.T @ (X * lam[:, None]) + prec
        step = np.linalg.solve(hess, grad)
        theta = theta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return theta, np.linalg.inv(hess)


def _rhat(chains):
    n = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean(axis=0)
    between = n * chains.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((n - 1) / n * within + between / n) / within)


def fit_poisson(connectors, counts, rng, n_chains=4, n_iter=3000, n_warm=1000):
    connectors = np.atleast_2d(np.asarray(connectors, dtype=float))
    if connectors.shape[0] != len(counts):
        connectors = connectors.T
    z_mean, z_sd = connectors.mean(axis=0), connectors.std(axis=0)
    X = np.column_stack([np.ones(len(counts)), (connectors - z_mean) / z_sd])
    y = np.asarray(counts, dtype=float)
    mu0 = np.log(max(y.mean(), 0.1))

    mode, cov = _mode(X, y, mu0)
    d = len(mode)
    chol = np.linalg.cholesky(2.4 ** 2 / d * cov)
    chains = np.empty((n_chains, n_iter, d))
    accepted = 0
    for c in range(n_chains):
        theta = mode + np.linalg.cholesky(cov) @ rng.standard_normal(d) * 2.0
        lp = _log_post(theta, X, y, mu0)
        for i in range(n_warm + n_iter):
            prop = theta + chol @ rng.standard_normal(d)
            lp_prop = _log_post(prop, X, y, mu0)
            if np.log(rng.random()) < lp_prop - lp:
                theta, lp = prop, lp_prop
                accepted += i >= n_warm
            if i >= n_warm:
                chains[c, i - n_warm] = theta
    return PoissonFit(chains.reshape(-1, d), _rhat(chains), z_mean, z_sd,
                      accepted / (n_chains * n_iter))
