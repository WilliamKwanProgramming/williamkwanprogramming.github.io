"""Discount margin of a floating-rate bullet bond from its clean price.

Standard floating-rate note arithmetic with a flat index rate: the margin m
solves  sum_i c * D_i + 100 * D_n = clean + accrued,  D_i = (1 + (r + m)/f)^(-f t_i).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def payment_dates(asof, maturity, freq=4):
    """Previous coupon date and the remaining coupon dates, stepping back from maturity."""
    asof, maturity = pd.Timestamp(asof), pd.Timestamp(maturity)
    step = 12 // freq
    dates, k = [], 0
    while True:
        d = maturity - pd.DateOffset(months=step * k)
        if d <= asof:
            return d, dates[::-1]
        dates.append(d)
        k += 1


def _schedule(asof, maturity, coupon_spread_bp, ref_rate, freq):
    prev, dates = payment_dates(asof, maturity, freq)
    asof = pd.Timestamp(asof)
    cpn = 100.0 * (ref_rate + coupon_spread_bp / 1e4) / freq
    t = np.array([(d - asof).days for d in dates]) / 365.0
    accrued = cpn * (asof - prev).days / (dates[0] - prev).days
    return cpn, t, accrued


def price_from_margin(margin_bp, coupon_spread_bp, asof, maturity, ref_rate=0.0, freq=4):
    """Clean price per 100 face implied by a discount margin."""
    cpn, t, accrued = _schedule(asof, maturity, coupon_spread_bp, ref_rate, freq)
    disc = (1.0 + (ref_rate + margin_bp / 1e4) / freq) ** (-freq * t)
    return float(cpn * disc.sum() + 100.0 * disc[-1] - accrued)


def margin_from_price(clean_price, coupon_spread_bp, asof, maturity, ref_rate=0.0, freq=4):
    """Discount margin in bp that reprices the bond to the quoted clean price."""
    if pd.Timestamp(maturity) <= pd.Timestamp(asof):
        return np.nan
    cpn, t, accrued = _schedule(asof, maturity, coupon_spread_bp, ref_rate, freq)
    target = clean_price + accrued

    def gap(m):
        disc = (1.0 + (ref_rate + m) / freq) ** (-freq * t)
        return cpn * disc.sum() + 100.0 * disc[-1] - target

    lo, hi = -0.5 - ref_rate, 5.0
    if gap(lo) * gap(hi) > 0:
        return np.nan
    return 1e4 * brentq(gap, lo, hi, xtol=1e-12)
