"""Step 2: fit an SVI smile (and the quadratic baseline) to every root, day and expiry.

Also runs a strike hold-out test: every third quote (sorted by strike) is held out, both models
are re-fit on the rest and scored on the held-out quotes.

Writes data/processed/svi_<ROOT>.parquet (one row per root, date, expiry).
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

Repo_Folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Repo_Folder / "src"))

from volsurf import svi  # noqa: E402

Data_Folder = Repo_Folder / "data" / "processed"
Min_Quotes = 8
Max_Years = 1.0
Max_Standardized_K = 8.0      # |k| / sqrt(T) cap: drops strikes more than 8 "standard deviations" out
Max_Vol_Spread = 0.15         # quotes wider than 15 vol points carry no information


def Select_Quotes(Group: pd.DataFrame) -> pd.DataFrame:
    """Out-of-the-money, two-sided quotes with a solved vol, a usable spread and a sane strike."""
    Years = Group["T"].iloc[0]
    Root_Years = np.sqrt(Years)

    Out_Of_Money = Group["otm"].tolist()
    Two_Sided = Group["two_sided"].tolist()
    Vols = Group["iv"].tolist()
    Spreads = Group["iv_spread"].tolist()
    Log_Moneyness = Group["k"].tolist()

    # rows passing every check
    Good_Rows = []
    for Row in range(len(Vols)):
        if not Out_Of_Money[Row]:
            continue
        if not Two_Sided[Row]:
            continue
        if pd.isna(Vols[Row]):
            continue
        if not (Spreads[Row] < Max_Vol_Spread):
            continue
        if not (abs(Log_Moneyness[Row]) / Root_Years <= Max_Standardized_K):
            continue
        Good_Rows.append(Row)

    Quotes = Group.iloc[Good_Rows]
    return Quotes.sort_values("K")


def Root_Mean_Square(Errors) -> float:
    """Square root of the average squared error."""
    Squares = []
    for Error in Errors:
        Squares.append(Error * Error)
    return float(np.sqrt(np.mean(np.array(Squares))))


def Errors_Against(Model_Vols, Quoted_Vols):
    """Model vol minus quoted vol, quote by quote."""
    Errors = []
    for Position in range(len(Quoted_Vols)):
        Errors.append(Model_Vols[Position] - Quoted_Vols[Position])
    return Errors


def Share_Inside_Spread(Errors, Spreads) -> float:
    """Share of quotes where the model is within half the bid-ask spread."""
    Inside = 0
    for Position in range(len(Errors)):
        if abs(Errors[Position]) <= 0.5 * Spreads[Position]:
            Inside = Inside + 1
    return float(Inside / len(Errors))


def Split_Holdout(Values):
    """Split a list into (kept, held out): every third item, starting with the second, is held out."""
    Kept = []
    Held = []
    for Position in range(len(Values)):
        if Position % 3 == 1:
            Held.append(Values[Position])
        else:
            Kept.append(Values[Position])
    return np.array(Kept), np.array(Held)


def Fit_One_Expiry(Root, Trade_Date, Expiry, Group, Quotes):
    """Fit both models to one smile and return its summary row."""
    Years = float(Group["T"].iloc[0])
    Log_Moneyness = Quotes["k"].to_numpy()
    Vols = Quotes["iv"].to_numpy()
    Spreads = Quotes["iv_spread"].to_numpy()

    # fit on all quotes
    Svi_Params = svi.Fit_Svi(Log_Moneyness, Vols, Years, Spreads)
    Quad_Coefs = svi.Fit_Quadratic(Log_Moneyness, Vols, Years, Spreads)
    Svi_Errors = Errors_Against(svi.Svi_Implied_Vol_List(Svi_Params, Log_Moneyness, Years), Vols)
    Quad_Errors = Errors_Against(svi.Quadratic_Implied_Vol_List(Quad_Coefs, Log_Moneyness, Years), Vols)

    # strike hold-out test
    Train_K, Test_K = Split_Holdout(Log_Moneyness)
    Train_Vols, Test_Vols = Split_Holdout(Vols)
    Train_Spreads, Test_Spreads = Split_Holdout(Spreads)
    Holdout_Svi = svi.Fit_Svi(Train_K, Train_Vols, Years, Train_Spreads)
    Holdout_Quad = svi.Fit_Quadratic(Train_K, Train_Vols, Years, Train_Spreads)
    Holdout_Svi_Errors = Errors_Against(svi.Svi_Implied_Vol_List(Holdout_Svi, Test_K, Years), Test_Vols)
    Holdout_Quad_Errors = Errors_Against(svi.Quadratic_Implied_Vol_List(Holdout_Quad, Test_K, Years), Test_Vols)

    # butterfly arbitrage check
    K_Grid = np.linspace(Log_Moneyness.min(), Log_Moneyness.max(), 200)
    G_Min = float(np.min(svi.Durrleman_G_List(Svi_Params, K_Grid)))

    # ATM level and slope
    Step = 1e-4
    Atm_Vol = svi.Svi_Implied_Vol(Svi_Params, 0.0, Years)
    Vol_Up = svi.Svi_Implied_Vol(Svi_Params, Step, Years)
    Vol_Down = svi.Svi_Implied_Vol(Svi_Params, -Step, Years)
    Atm_Skew = (Vol_Up - Vol_Down) / (2 * Step)

    # puts and calls
    Is_Put = Group["cp"] == "P"
    Is_Call = Group["cp"] == "C"

    return {
        "root": Root, "date": Trade_Date, "expiry": Expiry, "T": Years, "F": float(Group["F"].iloc[0]),
        "n_quotes": len(Quotes),
        "k_min": float(Log_Moneyness.min()), "k_max": float(Log_Moneyness.max()),
        "a": Svi_Params[0], "b": Svi_Params[1], "rho": Svi_Params[2], "m": Svi_Params[3], "s": Svi_Params[4],
        "atm_iv": float(Atm_Vol),
        "atm_skew": float(Atm_Skew),
        "rmse_svi": Root_Mean_Square(Svi_Errors), "rmse_quad": Root_Mean_Square(Quad_Errors),
        "inside_svi": Share_Inside_Spread(Svi_Errors, Spreads),
        "inside_quad": Share_Inside_Spread(Quad_Errors, Spreads),
        "cv_rmse_svi": Root_Mean_Square(Holdout_Svi_Errors), "cv_rmse_quad": Root_Mean_Square(Holdout_Quad_Errors),
        "butterfly_g_min": G_Min, "butterfly_ok": G_Min >= 0,
        "oi_put": float(Group.loc[Is_Put, "oi"].sum()), "oi_call": float(Group.loc[Is_Call, "oi"].sum()),
        "vol_put": float(Group.loc[Is_Put, "volume"].sum()),
        "vol_call": float(Group.loc[Is_Call, "volume"].sum()),
    }


def Fit_Day(Job):
    """Fit every expiry of one root and day. Job = (root, date, that day's quotes)."""
    Root = Job[0]
    Trade_Date = Job[1]
    Day_Quotes = Job[2]

    Rows = []
    for Expiry, Group in Day_Quotes.groupby("expiry", sort=True):
        # skip long expiries
        Years = float(Group["T"].iloc[0])
        if Years > Max_Years:
            continue

        # skip thin smiles
        Quotes = Select_Quotes(Group)
        if len(Quotes) < Min_Quotes:
            continue

        Rows.append(Fit_One_Expiry(Root, Trade_Date, Expiry, Group, Quotes))
    return Rows


def Main() -> None:
    # roots from the command line
    Roots = sys.argv[1:]
    if len(Roots) == 0:
        Roots = ["SPXW", "NDXP"]

    for Root in Roots:
        Start_Time = time.time()
        Options = pd.read_parquet(Data_Folder / f"options_{Root}.parquet")

        # one job per day
        Jobs = []
        for Trade_Date, Day_Quotes in Options.groupby("date", sort=True):
            Jobs.append((Root, Trade_Date, Day_Quotes))

        # run days in parallel
        Rows = []
        with ProcessPoolExecutor(max_workers=16) as Pool:
            for Day_Rows in Pool.map(Fit_Day, Jobs, chunksize=2):
                for Row in Day_Rows:
                    Rows.append(Row)

        # save the fits
        Fits = pd.DataFrame(Rows)
        Fits.to_parquet(Data_Folder / f"svi_{Root}.parquet", index=False)

        # short summary
        Seconds = time.time() - Start_Time
        print(f"{Root}: {len(Fits):,} smile fits, median RMSE svi {Fits['rmse_svi'].median():.4f} "
              f"quad {Fits['rmse_quad'].median():.4f}; holdout svi {Fits['cv_rmse_svi'].median():.4f} "
              f"quad {Fits['cv_rmse_quad'].median():.4f}; butterfly-free {Fits['butterfly_ok'].mean():.1%}; "
              f"{Seconds:.0f}s")


if __name__ == "__main__":
    Main()
