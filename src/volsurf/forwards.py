"""Forward price and discount factor for each expiry, from put-call parity.

For European index options, call price minus put price at the same strike K is

    C(K) - P(K) = DF * (F - K)

which is a straight line in K with slope -DF and intercept DF * F. We fit that line to
call-minus-put mid prices near the money, drop outliers, and read F and DF off the line.
For short expiries (under 0.1 years) the slope is too flat to pin down DF, so we use
DF = exp(-r * T), with r the day's interest rate from the longer expiries, and
F = median of K + (C - P) / DF.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Strikes_Near_Money = 20          # strikes used in the fit
Min_Pairs = 5                    # fewest call/put pairs allowed
Mad_Multiplier = 4.0 * 1.4826    # outlier cutoff, in MADs
Mad_Floor = 0.05                 # smallest outlier cutoff
Long_Years = 0.1                 # "long" expiry threshold
Default_Rate = 0.04              # rate if none found


def Mid_By_Strike(Group, Call_Or_Put):
    """Dictionary {strike: mid price} for the two-sided quotes of one type ("C" or "P")."""
    Mids = {}
    Types = Group["cp"].tolist()
    Two_Sided = Group["two_sided"].tolist()
    Strikes = Group["K"].tolist()
    Mid_Prices = Group["mid"].tolist()

    # keep matching quotes
    for Row in range(len(Types)):
        if Types[Row] == Call_Or_Put and Two_Sided[Row]:
            Mids[Strikes[Row]] = Mid_Prices[Row]
    return Mids


def Parity_Pairs(Group):
    """Strikes near the money and their call-minus-put mid price, for one expiry."""
    Call_Mids = Mid_By_Strike(Group, "C")
    Put_Mids = Mid_By_Strike(Group, "P")

    # strikes with both
    All_Strikes = []
    All_Differences = []
    for Strike in Call_Mids:
        if Strike in Put_Mids:
            All_Strikes.append(Strike)
            All_Differences.append(Call_Mids[Strike] - Put_Mids[Strike])

    if len(All_Strikes) == 0:
        return np.array(All_Strikes, dtype=float), np.array(All_Differences, dtype=float)

    # rough forward guess
    Best = 0
    for Position in range(len(All_Differences)):
        if abs(All_Differences[Position]) < abs(All_Differences[Best]):
            Best = Position
    Rough_Forward = All_Strikes[Best] + All_Differences[Best]

    # distance from the guess
    Distances = []
    for Strike in All_Strikes:
        Distances.append(abs(Strike - Rough_Forward))
    Closest_First = np.argsort(np.array(Distances))

    # keep the closest strikes
    Near_Strikes = []
    Near_Differences = []
    for Position in Closest_First[:Strikes_Near_Money]:
        Near_Strikes.append(All_Strikes[Position])
        Near_Differences.append(All_Differences[Position])
    return np.array(Near_Strikes, dtype=float), np.array(Near_Differences, dtype=float)


def Robust_Line(Strikes, Differences):
    """Fit Differences = Intercept + Slope * Strikes, refitting twice without outliers."""
    Keep = []
    for Position in range(len(Strikes)):
        Keep.append(True)

    for Round in range(2):
        # points still kept
        Kept_Strikes = []
        Kept_Differences = []
        for Position in range(len(Strikes)):
            if Keep[Position]:
                Kept_Strikes.append(Strikes[Position])
                Kept_Differences.append(Differences[Position])

        # straight-line fit
        Line = np.polyfit(np.array(Kept_Strikes), np.array(Kept_Differences), 1)
        Slope = Line[0]
        Intercept = Line[1]

        # distance from the line
        Residuals = []
        for Position in range(len(Strikes)):
            Residuals.append(Differences[Position] - (Intercept + Slope * Strikes[Position]))

        # median absolute deviation
        Kept_Residuals = []
        for Position in range(len(Strikes)):
            if Keep[Position]:
                Kept_Residuals.append(Residuals[Position])
        Middle = np.median(np.array(Kept_Residuals))
        Deviations = []
        for Value in Kept_Residuals:
            Deviations.append(abs(Value - Middle))
        Cutoff = max(np.median(np.array(Deviations)) * Mad_Multiplier, Mad_Floor)

        # new keep list
        New_Keep = []
        for Value in Residuals:
            New_Keep.append(abs(Value) <= Cutoff)

        # stop if too few or unchanged
        if New_Keep.count(True) < Min_Pairs or New_Keep == Keep:
            break
        Keep = New_Keep

    return Intercept, Slope, Keep.count(True)


def Forward_From_Rate(Strikes, Differences, Discount_Factor):
    """Median of K + (C - P) / DF over the pairs."""
    Estimates = []
    for Position in range(len(Strikes)):
        Estimates.append(Strikes[Position] + Differences[Position] / Discount_Factor)
    return float(np.median(np.array(Estimates)))


def Day_Rate(Pairs_By_Expiry, Previous_Rate, Fixed_Rate):
    """The day's interest rate: median over long expiries of -ln(DF) / T."""
    Rates = []
    for Expiry in Pairs_By_Expiry:
        Strikes, Differences, Years = Pairs_By_Expiry[Expiry]
        if Years >= Long_Years and len(Strikes) >= Min_Pairs:
            Intercept, Slope, Count = Robust_Line(Strikes, Differences)
            Discount_Factor = -Slope
            # only sensible values
            if Discount_Factor > 0.5 and Discount_Factor < 1.05:
                Rates.append(-np.log(Discount_Factor) / Years)

    # pick the rate
    if len(Rates) > 0:
        Rate = float(np.median(Rates))
    elif Previous_Rate is not None:
        Rate = Previous_Rate
    else:
        Rate = Default_Rate

    # override if given
    if Fixed_Rate is not None:
        Rate = Fixed_Rate
    return Rate


def Expiry_Forwards(Chain: pd.DataFrame, Previous_Rate: float | None = None,
                    Fixed_Rate: float | None = None) -> pd.DataFrame:
    """One row per expiry: forward F, discount factor DF, and how they were found.

    Fixed_Rate: use this rate instead of estimating it. NDX uses the SPX rate (same risk-free
    rate, but NDX's long-dated quotes are too thin to pin it down).
    """
    # pairs per expiry
    Pairs_By_Expiry = {}
    for Expiry, Group in Chain.groupby("expiry", sort=True):
        Strikes, Differences = Parity_Pairs(Group)
        Years = float(Group["T"].iloc[0])
        Pairs_By_Expiry[Expiry] = (Strikes, Differences, Years)

    # step 1: the day's rate
    Rate = Day_Rate(Pairs_By_Expiry, Previous_Rate, Fixed_Rate)

    # step 2: forward per expiry
    Rows = []
    for Expiry in Pairs_By_Expiry:
        Strikes, Differences, Years = Pairs_By_Expiry[Expiry]
        if len(Strikes) < Min_Pairs:
            continue

        if Years >= Long_Years:
            # read off the line
            Intercept, Slope, Count = Robust_Line(Strikes, Differences)
            Discount_Factor = -Slope
            Method = "ols"
            if Discount_Factor > 0:
                Forward = Intercept / Discount_Factor
            else:
                Forward = np.nan

            # fall back to rate
            Rate_Discount = np.exp(-Rate * Years)
            Is_Sensible = Discount_Factor > 0.5 and Discount_Factor < 1.05
            if not Is_Sensible or abs(Discount_Factor - Rate_Discount) > 0.02:
                Discount_Factor = np.exp(-Rate * Years)
                Method = "rate"
                Forward = Forward_From_Rate(Strikes, Differences, Discount_Factor)
        else:
            # short expiry: use rate
            Discount_Factor = np.exp(-Rate * Years)
            Method = "rate"
            Count = len(Strikes)
            Forward = Forward_From_Rate(Strikes, Differences, Discount_Factor)

        # keep valid forwards
        if np.isfinite(Forward) and Forward > 0:
            Rows.append({"expiry": Expiry, "T": Years, "F": Forward, "DF": Discount_Factor, "n_pairs": Count,
                         "method": Method, "r_day": Rate})
    return pd.DataFrame(Rows)
