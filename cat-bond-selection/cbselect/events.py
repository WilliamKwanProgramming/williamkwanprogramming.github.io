"""Event-loss scenarios for a synthetic cat bond universe.

Each scenario is one simulated year. Every peril group has one standard normal
severity driver per year and one event date. A bond's own driver mixes its
peril's driver with bond-specific noise (a one-factor Gaussian copula), and the
bond loses principal linearly between an attachment and an exhaustion level of
that driver.
"""
from dataclasses import dataclass

import numpy as np

PERILS = ("wind_us", "quake_us", "multi", "wind_eu", "pacific")
PERIL_SHARE = (0.45, 0.15, 0.15, 0.10, 0.15)
# Share of a bond's driver variance that comes from its peril group.
GROUP_CORR = 0.55


@dataclass
class Scenarios:
    group_driver: np.ndarray  # (S, P) severity driver of each peril group
    event_time: np.ndarray    # (S, P) event date as a fraction of the year
    bond_noise: np.ndarray    # (S, N) bond-specific noise


def _event_times(rng, n_scen):
    """Event dates in [0, 1), where 0 is 1 January.

    The shapes are invented. They only reproduce the broad pattern that
    hurricane and typhoon losses cluster in late summer and European
    windstorm losses in winter, while earthquakes have no season.
    """
    wind_us = rng.beta(9.0, 4.0, n_scen)
    quake_us = rng.random(n_scen)
    wind_eu = np.mod(0.97 + 0.08 * rng.standard_normal(n_scen), 1.0)
    pacific = rng.beta(8.0, 4.0, n_scen)
    return wind_us, quake_us, wind_eu, pacific


def make_scenarios(n_scen, n_secondary, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_scen, 4))
    t_wind_us, t_quake_us, t_wind_eu, t_pacific = _event_times(rng, n_scen)

    # A multi-peril bond responds to the worse of US wind and US quake.
    wind_worse = z[:, 0] >= z[:, 1]
    multi = np.where(wind_worse, z[:, 0], z[:, 1])
    t_multi = np.where(wind_worse, t_wind_us, t_quake_us)

    group_driver = np.column_stack([z[:, 0], z[:, 1], multi, z[:, 2], z[:, 3]])
    event_time = np.column_stack([t_wind_us, t_quake_us, t_multi, t_wind_eu, t_pacific])
    bond_noise = rng.standard_normal((n_scen, n_secondary))
    return Scenarios(
        group_driver.astype(np.float32),
        event_time.astype(np.float32),
        bond_noise.astype(np.float32),
    )


def bond_drivers(scen, peril_idx):
    """(S, N) driver of each bond."""
    a = np.float32(np.sqrt(GROUP_CORR))
    b = np.float32(np.sqrt(1.0 - GROUP_CORR))
    return a * scen.group_driver[:, peril_idx] + b * scen.bond_noise


def exposure_mask(scen, peril_idx, years_left):
    """True where the scenario's event falls before the bond matures."""
    return scen.event_time[:, peril_idx] < np.asarray(years_left, dtype=np.float32)


def calibrate_layers(drivers, attach_prob, exhaust_prob):
    """Attachment and exhaustion levels as empirical quantiles of each driver."""
    n = drivers.shape[1]
    attach = np.empty(n, dtype=np.float32)
    exhaust = np.empty(n, dtype=np.float32)
    for j in range(n):
        attach[j], exhaust[j] = np.quantile(
            drivers[:, j], [1.0 - attach_prob[j], 1.0 - exhaust_prob[j]]
        )
    return attach, exhaust


def loss_fraction(drivers, attach, exhaust, mask=None, shift=None):
    """Principal lost in each scenario, between 0 and 1.

    shift lowers (positive values) or raises both levels of a bond. It
    represents an error in the modelled hazard and is how parameter
    uncertainty about expected loss enters a draw.
    """
    lo = attach if shift is None else attach - shift
    width = exhaust - attach
    loss = np.clip((drivers - lo) / width, 0.0, 1.0)
    if mask is not None:
        loss = loss * mask
    return loss.astype(np.float32, copy=False)
