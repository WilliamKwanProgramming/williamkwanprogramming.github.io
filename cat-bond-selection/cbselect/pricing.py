"""Price and one-year return of a floating-rate cat bond.

A cat bond pays the collateral return plus a fixed spread (its coupon spread).
Discounted at the collateral rate plus the market spread, its clean price is
close to par plus the gap between coupon spread and market spread times an
annuity factor. All returns here are in excess of the collateral rate, which
every bond, the index and cash earn alike.
"""
import numpy as np


def annuity(years, rate):
    """Present value of 1 a year paid continuously for `years`."""
    years = np.maximum(years, 0.0)
    return (1.0 - np.exp(-rate * years)) / rate


def clean_price(coupon, spread, years, rf):
    return 100.0 + 100.0 * (coupon - spread) * annuity(years, rf + spread)


def horizon_excess_return(price0, coupon, spread1, years, loss, rf):
    """Excess return over one year for 1 unit of money invested at price0.

    coupon, spread1 in decimals a year; years is time to maturity at the
    start; loss is the fraction of principal lost during the year.
    Coupons accrue on surviving principal, and a loss is assumed to fall
    halfway through the holding period on average. A bond that matures inside
    the year redeems at par on what survives and then earns the collateral
    rate, so it adds no excess return after maturity.
    """
    held = np.minimum(years, 1.0)
    carry = 100.0 * coupon * held * (1.0 - 0.5 * loss)
    price1 = clean_price(coupon, spread1, years - 1.0, rf)
    end = (1.0 - loss) * np.where(years > 1.0, price1, 100.0)
    return (end + carry) / price0 - 1.0
