"""Step 3: daily surface features, realized volatility, and the (date, expiry) modelling table.

Index level: the forward of the nearest expiry times its discount factor (about the index level
at 16:15 ET). Realized variance up to an expiry is the sum of squared daily log changes of that
level from the trade date to the expiry date, so implied and realized use the same clock.

Writes data/processed/daily.parquet and data/processed/samples.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

Repo_Folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Repo_Folder / "src"))

from volsurf import svi  # noqa: E402

Data_Folder = Repo_Folder / "data" / "processed"
Tenors = {"iv7": 7, "iv30": 30, "iv60": 60, "iv90": 90}   # column name: days
K_95 = np.log(0.95)     # strike at 95% of forward
K_105 = np.log(1.05)    # strike at 105% of forward
Svi_Columns = ["a", "b", "rho", "m", "s"]


def Interp_Total_Variance(Day_Fits: pd.DataFrame, Log_Moneyness: float, Years: float) -> float:
    """Total variance at one k and maturity, linear in T between the two nearest fitted smiles."""
    Fitted_Years = Day_Fits["T"].to_numpy()

    # variance on each smile
    Variances = []
    for Params in Day_Fits[Svi_Columns].to_numpy():
        Variances.append(svi.Svi_Total_Variance(Params, Log_Moneyness))

    # outside fitted range
    if Years < Fitted_Years[0] or Years > Fitted_Years[-1]:
        return np.nan
    return float(np.interp(Years, Fitted_Years, np.array(Variances)))


def Vol_From_Variance(Total_Variance: float, Years: float) -> float:
    """sqrt(w / T), or NaN when w is missing."""
    if np.isfinite(Total_Variance):
        return np.sqrt(Total_Variance / Years)
    return np.nan


def Calendar_Violations(Day_Fits: pd.DataFrame, Tolerance: float = 0.0) -> float:
    """Share of neighbouring expiry pairs where total variance falls with maturity somewhere on their
    common k range (by more than Tolerance times the shorter expiry's total variance)."""
    All_Params = Day_Fits[Svi_Columns].to_numpy()
    K_Mins = Day_Fits["k_min"].tolist()
    K_Maxes = Day_Fits["k_max"].tolist()

    Bad_Pairs = []
    for Position in range(len(Day_Fits) - 1):
        # shared strike range
        Low = max(K_Mins[Position], K_Mins[Position + 1])
        High = min(K_Maxes[Position], K_Maxes[Position + 1])
        if High <= Low:
            continue

        # compare the two smiles
        K_Grid = np.linspace(Low, High, 50)
        Shorter = svi.Svi_Total_Variance_List(All_Params[Position], K_Grid)
        Longer = svi.Svi_Total_Variance_List(All_Params[Position + 1], K_Grid)
        Falls = False
        for Point in range(len(K_Grid)):
            if Longer[Point] < Shorter[Point] * (1 - Tolerance) - 1e-9:
                Falls = True
        Bad_Pairs.append(Falls)

    if len(Bad_Pairs) == 0:
        return np.nan
    return float(np.mean(Bad_Pairs))


def Surface_Row(Trade_Date, Day_Fits: pd.DataFrame) -> dict:
    """Constant-maturity features of one day's surface."""
    Row = {"date": Trade_Date}

    # ATM vol per tenor
    for Name in Tenors:
        Years = Tenors[Name] / 365
        Row[Name] = Vol_From_Variance(Interp_Total_Variance(Day_Fits, 0.0, Years), Years)

    # 30-day vols at 95% and 105%
    Years_30 = 30 / 365
    Row["iv30_95"] = Vol_From_Variance(Interp_Total_Variance(Day_Fits, K_95, Years_30), Years_30)
    Row["iv30_105"] = Vol_From_Variance(Interp_Total_Variance(Day_Fits, K_105, Years_30), Years_30)

    # arbitrage checks
    Row["calendar_viol"] = Calendar_Violations(Day_Fits)
    Row["calendar_viol_5pct"] = Calendar_Violations(Day_Fits, 0.05)
    Row["butterfly_ok"] = Day_Fits["butterfly_ok"].mean()
    Row["n_expiries"] = len(Day_Fits)
    return Row


def Forward_Realized_Vol(Dates, Returns: pd.Series) -> list:
    """Realized vol over the next 30 calendar days, for each date (NaN near the end)."""
    Values = []
    for Start in range(len(Dates)):
        End_Time = pd.Timestamp(Dates[Start]) + pd.Timedelta(days=30)

        # last date in window
        Last = Start
        for Position in range(Start, len(Dates)):
            if pd.Timestamp(Dates[Position]) <= End_Time:
                Last = Position

        # window not complete
        if pd.Timestamp(Dates[-1]) < End_Time or Last == Start:
            Values.append(np.nan)
            continue

        # annualized realized vol
        Window = Returns.iloc[Start + 1:Last + 1]
        Sum_Squares = float((Window ** 2).sum())
        Days = (pd.Timestamp(Dates[Last]) - pd.Timestamp(Dates[Start])).days
        Values.append(np.sqrt(Sum_Squares * 365 / Days))
    return Values


def Build_Daily(Root, Fits, Level, Returns, Dates, Put_Call):
    """One row per day: surface features, returns, realized vols, put/call ratios."""
    Rows = []
    for Trade_Date, Day_Fits in Fits.groupby("date", sort=True):
        Day_Fits = Day_Fits.reset_index(drop=True)
        Rows.append(Surface_Row(Trade_Date, Day_Fits))
    Daily = pd.DataFrame(Rows).set_index("date")

    # skew, level, return
    Daily["skew30"] = Daily["iv30_95"] - Daily["iv30_105"]
    Daily["S"] = Level
    Daily["ret"] = Returns

    # trailing realized vol (calendar-day annualizing, matching the ACT/365 option clock)
    Calendar = pd.Series(pd.to_datetime(Dates), index=Dates)
    for Window in (5, 21):
        Sum_Squares = (Returns ** 2).rolling(Window).sum()
        Span_Days = (Calendar - Calendar.shift(Window)).dt.days
        Daily[f"rv{Window}"] = np.sqrt(Sum_Squares * 365 / Span_Days)
        Daily[f"ret{Window}"] = np.log(Level / Level.shift(Window))

    # drawdown and put/call
    Daily["drawdown21"] = Level / Level.rolling(21, min_periods=1).max() - 1
    Daily["pc_oi"] = Put_Call[("oi", "P")] / Put_Call[("oi", "C")]
    Daily["pc_volume"] = Put_Call[("volume", "P")] / Put_Call[("volume", "C")]

    # what iv30 forecasts
    Daily["rv30_fwd"] = Forward_Realized_Vol(Dates, Returns)
    Daily.insert(0, "root", Root)
    return Daily


def Build_Samples(Fits, Daily, Returns, Dates):
    """One row per (date, expiry): ATM implied vol to expiry vs realized vol to expiry."""
    # date -> position
    Position_Of = {}
    for Position in range(len(Dates)):
        Position_Of[Dates[Position]] = Position

    # running sum of squared returns
    Return_Values = Returns.fillna(0).to_numpy()
    Cumulative = [0.0]
    Running = 0.0
    for Value in Return_Values[1:]:
        Running = Running + Value * Value
        Cumulative.append(Running)

    # expiries we can score
    Has_Expiry_Date = Fits["expiry"].isin(list(Position_Of))
    Samples = Fits[Has_Expiry_Date].copy()

    # realized variance to expiry
    Start_Positions = Samples["date"].map(Position_Of).tolist()
    End_Positions = Samples["expiry"].map(Position_Of).tolist()
    Realized = []
    for Row in range(len(Start_Positions)):
        Realized.append(Cumulative[End_Positions[Row]] - Cumulative[Start_Positions[Row]])
    Samples["rv_total_var"] = Realized

    # compare with implied
    Samples["iv_total_var"] = Samples["atm_iv"] ** 2 * Samples["T"]
    Samples["rv_to_expiry"] = np.sqrt(Samples["rv_total_var"] / Samples["T"])
    Overestimate = []
    for Realized_Var, Implied_Var in zip(Samples["rv_total_var"].tolist(), Samples["iv_total_var"].tolist()):
        if Realized_Var < Implied_Var:
            Overestimate.append(1)
        else:
            Overestimate.append(0)
    Samples["overestimate"] = Overestimate
    Samples["days"] = Samples["T"] * 365

    # add that day's features
    Day_Features = Daily.drop(columns=["root"]).reset_index()
    return Samples.merge(Day_Features, on="date", how="left")


def Build(Root: str):
    """Daily table and samples table for one root."""
    Forwards = pd.read_parquet(Data_Folder / f"forwards_{Root}.parquet")
    Fits = pd.read_parquet(Data_Folder / f"svi_{Root}.parquet").sort_values(["date", "T"])
    Options = pd.read_parquet(Data_Folder / f"options_{Root}.parquet", columns=["date", "cp", "oi", "volume"])

    # index level per day
    Nearest = Forwards.sort_values("T").groupby("date").first()
    Level = (Nearest["F"] * Nearest["DF"]).rename("S").sort_index()
    Dates = list(Level.index)
    Returns = np.log(Level).diff().rename("ret")

    # put and call totals
    Totals = Options.groupby(["date", "cp"])[["oi", "volume"]].sum()
    Put_Call = Totals.unstack("cp")

    Daily = Build_Daily(Root, Fits, Level, Returns, Dates, Put_Call)
    Samples = Build_Samples(Fits, Daily, Returns, Dates)
    return Daily.reset_index(), Samples


def Main() -> None:
    Daily_Tables = []
    Sample_Tables = []
    for Root in ("SPXW", "NDXP"):
        Daily, Samples = Build(Root)
        Daily_Tables.append(Daily)
        Sample_Tables.append(Samples)
        print(f"{Root}: {len(Daily)} days, {len(Samples):,} (date, expiry) samples, "
              f"overestimate rate {Samples['overestimate'].mean():.1%}, mean iv30 {Daily['iv30'].mean():.3f}, "
              f"mean rv30_fwd {Daily['rv30_fwd'].mean():.3f}")

    # save both tables
    pd.concat(Daily_Tables, ignore_index=True).to_parquet(Data_Folder / "daily.parquet", index=False)
    pd.concat(Sample_Tables, ignore_index=True).to_parquet(Data_Folder / "samples.parquet", index=False)


if __name__ == "__main__":
    Main()
