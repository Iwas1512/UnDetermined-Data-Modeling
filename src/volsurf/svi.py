"""SVI smile fits (Gatheral's "raw SVI") and a simple quadratic baseline.

Raw SVI gives the total implied variance w = sigma^2 * T as a function of
log-moneyness k = ln(K / F):

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + s^2) )

We fit in scaled units (x = k / sqrt(T) and v = w / T = sigma^2). This is the same curve with
a = T a', b = sqrt(T) b', m = sqrt(T) m', s = sqrt(T) s', and it lets one set of starting
values work for both a 1-day and a 1-year expiry. Each quote's error is measured in implied vol
and divided by half its bid-ask spread (in vol), so a quote counts as "fit" when the curve is
inside its spread.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

# allowed range of (a, b, rho, m, s)
Lower_Bounds = np.array([-1.0, 1e-6, -0.999, -5.0, 1e-4])
Upper_Bounds = np.array([4.0, 5.0, 0.999, 5.0, 10.0])

# starting guesses for (b, rho, m, s)
Starting_Guesses = [(0.1, -0.6, 0.0, 0.2), (0.3, -0.3, 0.0, 0.8), (0.05, -0.9, 0.2, 0.1), (0.2, 0.0, 0.0, 0.4)]

Min_Spread = 0.005   # smallest spread used


def Svi_Total_Variance(Params, Log_Moneyness, Square_By_Multiplying=False):
    """Total variance w at one log-moneyness k, for SVI parameters (a, b, rho, m, s).

    (k - m)^2 can be computed as x ** 2 or as x * x. They can differ in the last digit, so the
    choice is kept the same as in the original code: x ** 2 for a single k, x * x when the
    original worked on a whole array of k values (numpy squares arrays by multiplying).
    """
    A = float(Params[0])
    B = float(Params[1])
    Rho = float(Params[2])
    M = float(Params[3])
    S = float(Params[4])

    # the SVI formula
    Shift = Log_Moneyness - M
    if Square_By_Multiplying:
        Shift_Squared = Shift * Shift
    else:
        Shift_Squared = Shift ** 2
    Root = math.sqrt(Shift_Squared + S * S)
    return A + B * (Rho * Shift + Root)


def Svi_Total_Variance_List(Params, Log_Moneyness_List):
    """Total variance at every log-moneyness in the list."""
    Values = []
    for K in Log_Moneyness_List:
        Values.append(Svi_Total_Variance(Params, float(K), Square_By_Multiplying=True))
    return np.array(Values, dtype=float)


def Scaled_To_Raw(Scaled_Params, Years):
    """Convert fitted parameters from scaled units back to raw SVI units."""
    A = Scaled_Params[0]
    B = Scaled_Params[1]
    Rho = Scaled_Params[2]
    M = Scaled_Params[3]
    S = Scaled_Params[4]
    Root_Years = np.sqrt(Years)
    return np.array([A * Years, B * Root_Years, Rho, M * Root_Years, S * Root_Years])


def Svi_Implied_Vol(Params, Log_Moneyness, Years, Square_By_Multiplying=False):
    """Implied vol at one log-moneyness: sqrt(w / T)."""
    W = Svi_Total_Variance(Params, float(Log_Moneyness), Square_By_Multiplying)

    # avoid negative variance
    if W < 1e-12:
        W = 1e-12
    return math.sqrt(W / Years)


def Svi_Implied_Vol_List(Params, Log_Moneyness_List, Years):
    """Implied vol at every log-moneyness in the list."""
    Vols = []
    for K in Log_Moneyness_List:
        Vols.append(Svi_Implied_Vol(Params, K, Years, Square_By_Multiplying=True))
    return np.array(Vols, dtype=float)


def Svi_Residuals(Scaled_Params, X_Values, Vols, Scales):
    """Fit error of each quote: (model vol - quoted vol) / scale."""
    Residuals = []
    for Position in range(len(X_Values)):
        W = Svi_Total_Variance(Scaled_Params, X_Values[Position], Square_By_Multiplying=True)
        # avoid negative variance
        if W < 1e-12:
            W = 1e-12
        Model_Vol = math.sqrt(W)
        Residuals.append((Model_Vol - Vols[Position]) / Scales[Position])
    return np.array(Residuals, dtype=float)


def Fit_Scaled_Svi(X_Values, Vols, Scales):
    """Best SVI fit in scaled units, trying each starting guess."""
    # smallest quoted variance
    Smallest_Variance = Vols[0] * Vols[0]
    for Vol in Vols:
        if Vol * Vol < Smallest_Variance:
            Smallest_Variance = Vol * Vol

    Best = None
    for Guess in Starting_Guesses:
        B = Guess[0]
        Rho = Guess[1]
        M = Guess[2]
        S = Guess[3]

        # starting level a
        A = max(Smallest_Variance - B * S * np.sqrt(1 - Rho * Rho), -0.5)

        # keep start inside bounds
        Start = [A, B, Rho, M, S]
        for Position in range(5):
            Low = Lower_Bounds[Position] + 1e-9
            High = Upper_Bounds[Position] - 1e-9
            if Start[Position] < Low:
                Start[Position] = Low
            if Start[Position] > High:
                Start[Position] = High
        Start = np.array(Start, dtype=float)

        # least-squares fit
        Result = least_squares(Svi_Residuals, Start, args=(X_Values, Vols, Scales),
                               bounds=(Lower_Bounds, Upper_Bounds), loss="soft_l1", f_scale=1.0,
                               x_scale="jac", max_nfev=400)

        # keep the best one
        if Best is None or Result.cost < Best.cost:
            Best = Result
    return Best.x


def Scale_Strikes(Log_Moneyness_List, Years):
    """x = k / sqrt(T) for every quote."""
    Root_Years = np.sqrt(Years)
    X_Values = []
    for K in Log_Moneyness_List:
        X_Values.append(float(K / Root_Years))
    return X_Values


def Spread_Scales(Vol_Spreads):
    """Half of each quote's bid-ask spread in vol, with a floor."""
    Scales = []
    for Spread in Vol_Spreads:
        Scale = 0.5 * Spread
        if Scale < Min_Spread / 2:
            Scale = Min_Spread / 2
        Scales.append(float(Scale))
    return Scales


def Fit_Svi(Log_Moneyness_List, Vols, Years, Vol_Spreads):
    """Raw SVI parameters for one expiry (from its out-of-the-money quotes)."""
    X_Values = Scale_Strikes(Log_Moneyness_List, Years)
    Scales = Spread_Scales(Vol_Spreads)

    # plain Python numbers
    Vol_Values = []
    for Vol in Vols:
        Vol_Values.append(float(Vol))

    Scaled_Params = Fit_Scaled_Svi(X_Values, Vol_Values, Scales)
    return Scaled_To_Raw(Scaled_Params, Years)


def Fit_Quadratic(Log_Moneyness_List, Vols, Years, Vol_Spreads):
    """Baseline: vol = c0 + c1 x + c2 x^2 with x = k / sqrt(T), same weights as SVI."""
    X_Values = Scale_Strikes(Log_Moneyness_List, Years)

    # weight = 1 / scale
    Weights = []
    for Scale in Spread_Scales(Vol_Spreads):
        Weights.append(1.0 / Scale)

    return np.polyfit(np.array(X_Values), np.array(Vols, dtype=float), 2, w=np.array(Weights))


def Quadratic_Implied_Vol_List(Coefficients, Log_Moneyness_List, Years):
    """Baseline implied vol at every log-moneyness in the list."""
    X_Values = Scale_Strikes(Log_Moneyness_List, Years)
    return np.polyval(Coefficients, np.array(X_Values))


def Durrleman_G(Params, Log_Moneyness):
    """Butterfly-arbitrage check at one k: the smile is arbitrage-free where this is >= 0."""
    B = float(Params[1])
    Rho = float(Params[2])
    M = float(Params[3])
    S = float(Params[4])
    K = float(Log_Moneyness)

    # pieces of the formula
    Shift = K - M
    Root = math.sqrt(Shift * Shift + S * S)
    W = Svi_Total_Variance(Params, K, Square_By_Multiplying=True)
    Slope = B * (Rho + Shift / Root)
    Curvature = B * S * S / Root ** 3

    # put them together
    First = 1 - K * Slope / (2 * W)
    return First * First - (Slope * Slope / 4) * (1 / W + 0.25) + Curvature / 2


def Durrleman_G_List(Params, Log_Moneyness_List):
    """Butterfly-arbitrage check at every k in the list."""
    Values = []
    for K in Log_Moneyness_List:
        Values.append(Durrleman_G(Params, K))
    return np.array(Values, dtype=float)
