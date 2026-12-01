"""Step 1: raw OPRA files -> cleaned option chains with forwards and implied vols (parquet).

    OPRA_DATA_DIR=<raw opra dir> python scripts/01_prepare_data.py

Writes data/processed/options_<ROOT>.parquet and forwards_<ROOT>.parquet for SPXW and NDXP.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

Repo_Folder = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Repo_Folder / "src"))
warnings.filterwarnings("ignore", message=".*inplace.*")

from volsurf.data import Discover_Files, Load_Day, Roots, Trading_Dates  # noqa: E402

Output_Folder = Repo_Folder / "data" / "processed"


def Previous_Trading_Day_Map(Dates):
    """{date: the trading day before it}. The first date has none."""
    Previous_Of = {}
    for Position in range(1, len(Dates)):
        Previous_Of[Dates[Position]] = Dates[Position - 1]
    return Previous_Of


def Add_Open_Interest(Options: pd.DataFrame, Dates) -> pd.DataFrame:
    """Move open interest to the right day.

    File D carries the open interest at the close of the PREVIOUS trading day, so the open
    interest at the close of day D comes from the next file. (The last day has none.)
    """
    Open_Interest = Options[["date", "symbol", "oi_prev"]].copy()

    # shift back one day
    Open_Interest["date"] = Open_Interest["date"].map(Previous_Trading_Day_Map(Dates))
    Open_Interest = Open_Interest.dropna(subset=["date"])
    Open_Interest = Open_Interest.rename(columns={"oi_prev": "oi"})

    # attach to the options
    Options = Options.merge(Open_Interest, on=["date", "symbol"], how="left")
    return Options.drop(columns="oi_prev")


def Prepare_Root(Files, Root, Spx_Rate_By_Day):
    """Clean every trading day of one root and save its two tables."""
    Start_Time = time.time()
    Dates = Trading_Dates(Files, Root)
    Option_Tables = []
    Forward_Tables = []
    Previous_Rate = None

    for Trade_Date in Dates:
        # NDX reuses the SPX rate
        if Root == "SPXW":
            Fixed_Rate = None
        else:
            Fixed_Rate = Spx_Rate_By_Day.get(Trade_Date)

        Options_Day, Forwards_Day = Load_Day(Files, Root, Trade_Date, Previous_Rate, Fixed_Rate)

        # remember today's rate
        Previous_Rate = float(Forwards_Day["r_day"].iloc[0])
        if Root == "SPXW":
            Spx_Rate_By_Day[Trade_Date] = Previous_Rate

        Option_Tables.append(Options_Day)
        Forward_Tables.append(Forwards_Day)

    # stack all days
    Options = pd.concat(Option_Tables, ignore_index=True)
    Forwards = pd.concat(Forward_Tables, ignore_index=True)
    Options = Add_Open_Interest(Options, Dates)

    # save both tables
    Options.to_parquet(Output_Folder / f"options_{Root}.parquet", index=False)
    Forwards.to_parquet(Output_Folder / f"forwards_{Root}.parquet", index=False)

    # short summary
    With_Vol = int(Options["iv"].notna().sum())
    Seconds = time.time() - Start_Time
    print(f"{Root}: {len(Dates)} days {Dates[0]}..{Dates[-1]}, {len(Options):,} series-days, "
          f"{With_Vol:,} with IV, {len(Forwards):,} expiry-days, {Seconds:.0f}s")


def Main() -> None:
    Output_Folder.mkdir(parents=True, exist_ok=True)
    Files = Discover_Files()

    # SPXW first: its rate is reused for NDXP
    Spx_Rate_By_Day = {}
    for Root in Roots:
        Prepare_Root(Files, Root, Spx_Rate_By_Day)


if __name__ == "__main__":
    Main()
