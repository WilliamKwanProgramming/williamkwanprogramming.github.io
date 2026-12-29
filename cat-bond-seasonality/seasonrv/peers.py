"""Peer valuation: scale the spreads of similar bonds from other deals to the target's risk."""

import numpy as np
import pandas as pd
from scipy.stats import theilslopes


def loglog_exponent(risk, spread):
    """Theil-Sen slope of ln(spread) on ln(risk)."""
    return float(theilslopes(np.log(spread), np.log(risk))[0])


def value_cross_section(df, risk_col, spread_col="margin_bp", k=8, tau_weight=0.3,
                        exponent=None):
    """Peer-implied spread for every bond on one date.

    Peers are the k nearest bonds from other deals, with distance
    |ln r_i - ln r_j| + tau_weight * |tau_i - tau_j|. Each peer spread is scaled
    by (r_i / r_j)^b and the median is taken. When exponent is None, b is the
    Theil-Sen slope across the bonds outside the target's deal.
    """
    r = df[risk_col].to_numpy(float)
    s = df[spread_col].to_numpy(float)
    tau = df["tau"].to_numpy(float)
    deal = df["deal"].to_numpy()
    ln_r = np.log(r)

    implied = np.full(len(df), np.nan)
    b_used = np.full(len(df), np.nan)
    for d in np.unique(deal):
        others = deal != d
        if others.sum() < k + 2:
            continue
        b = exponent if exponent is not None else loglog_exponent(r[others], s[others])
        o_idx = np.flatnonzero(others)
        for i in np.flatnonzero(~others):
            dist = np.abs(ln_r[o_idx] - ln_r[i]) + tau_weight * np.abs(tau[o_idx] - tau[i])
            near = o_idx[np.argsort(dist, kind="stable")[:k]]
            implied[i] = np.median(s[near] * (r[i] / r[near]) ** b)
            b_used[i] = b
    return implied, b_used


def value_panel(panel, risk_col, exponent=None, **kwargs):
    """Apply value_cross_section date by date. Returns implied spreads and exponents."""
    implied = pd.Series(np.nan, index=panel.index)
    b_used = pd.Series(np.nan, index=panel.index)
    for _, grp in panel.groupby("date"):
        imp, b = value_cross_section(grp, risk_col, exponent=exponent, **kwargs)
        implied.loc[grp.index] = imp
        b_used.loc[grp.index] = b
    return implied, b_used
