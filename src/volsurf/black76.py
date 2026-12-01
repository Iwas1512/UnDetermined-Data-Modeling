"""Black-76 option prices, vega, and an implied-volatility solver.

Index options are priced from the forward price F (found from put-call parity),
so we never have to estimate dividends or interest rates separately:

    call price = DF * (F * N(d1) - K * N(d2))

Here N is the standard normal CDF, K is the strike, and DF is the discount factor.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

Sqrt_Two_Pi = np.sqrt(2.0 * np.pi)


def Compute_D1(Forward, Strike, Years, Sigma):
    """Return d1 and sigma * sqrt(T) for one option."""
    # spread of the log price
    Sigma_Root_T = Sigma * np.sqrt(Years)

    # the usual d1 formula
    Log_Ratio = np.log(Forward / Strike)
    D1 = (Log_Ratio + 0.5 * Sigma_Root_T * Sigma_Root_T) / Sigma_Root_T
    return D1, Sigma_Root_T


def Option_Price(Forward, Strike, Years, Sigma, Discount_Factor, Is_Call):
    """Discounted Black-76 price of one call or put."""
    D1, Sigma_Root_T = Compute_D1(Forward, Strike, Years, Sigma)
    D2 = D1 - Sigma_Root_T

    # call or put formula
    if Is_Call:
        Undiscounted = Forward * ndtr(D1) - Strike * ndtr(D2)
    else:
        Undiscounted = Strike * ndtr(-D2) - Forward * ndtr(-D1)

    return Discount_Factor * Undiscounted


def Option_Vega(Forward, Strike, Years, Sigma, Discount_Factor):
    """How much the price moves per 1.00 of volatility, for one option."""
    D1, Sigma_Root_T = Compute_D1(Forward, Strike, Years, Sigma)

    # normal density part
    Exp_Term = np.exp(-0.5 * D1 * D1)
    return Discount_Factor * Forward * Exp_Term / Sqrt_Two_Pi * np.sqrt(Years)


def Option_Vega_List(Forwards, Strikes, Years_List, Sigmas, Discount_Factors):
    """Vega for every option in the lists."""
    Vegas = []
    for Row in range(len(Forwards)):
        One_Vega = Option_Vega(Forwards[Row], Strikes[Row], Years_List[Row], Sigmas[Row], Discount_Factors[Row])
        Vegas.append(One_Vega)
    return np.array(Vegas, dtype=float)


def Price_Is_Valid(Undiscounted_Price, Forward, Strike, Years, Is_Call):
    """True when the price is inside the no-arbitrage range, so a volatility exists."""
    # value if exercised now
    if Is_Call:
        Intrinsic = max(Forward - Strike, 0.0)
        Upper_Limit = Forward
    else:
        Intrinsic = max(Strike - Forward, 0.0)
        Upper_Limit = Strike

    # all three must hold
    if not (Undiscounted_Price > Intrinsic + 1e-12):
        return False
    if not (Undiscounted_Price < Upper_Limit):
        return False
    if not (Years > 0):
        return False
    return True


def Implied_Vol_One(Price, Forward, Strike, Years, Discount_Factor, Is_Call, Low=1e-4, High=5.0, Steps=80):
    """Implied volatility of one option by bisection. NaN if there is no valid answer."""
    Undiscounted_Price = Price / Discount_Factor

    # no answer exists
    if not Price_Is_Valid(Undiscounted_Price, Forward, Strike, Years, Is_Call):
        return np.nan

    # halve the range repeatedly
    Low_Sigma = Low
    High_Sigma = High
    for Step in range(Steps):
        Middle = 0.5 * (Low_Sigma + High_Sigma)
        Model_Price = Option_Price(Forward, Strike, Years, Middle, 1.0, Is_Call)
        if Model_Price > Undiscounted_Price:
            High_Sigma = Middle
        else:
            Low_Sigma = Middle

    # answer is the midpoint
    Sigma = 0.5 * (Low_Sigma + High_Sigma)

    # stuck at an edge
    if Sigma <= Low * 1.01 or Sigma >= High * 0.99:
        return np.nan
    return Sigma


def Implied_Vol(Prices, Forwards, Strikes, Years_List, Discount_Factors, Is_Call_List):
    """Implied volatility for every option in the lists (NaN where none exists)."""
    Vols = []
    for Row in range(len(Prices)):
        Price = float(Prices[Row])

        # missing price
        if math.isnan(Price):
            Vols.append(np.nan)
            continue

        One_Vol = Implied_Vol_One(Price, float(Forwards[Row]), float(Strikes[Row]), float(Years_List[Row]),
                                  float(Discount_Factors[Row]), bool(Is_Call_List[Row]))
        Vols.append(One_Vol)
    return np.array(Vols, dtype=float)
