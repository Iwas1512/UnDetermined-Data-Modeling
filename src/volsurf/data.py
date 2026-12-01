"""Read Databento OPRA.PILLAR definition + statistics files into one clean option chain per day.

What the raw data is (see notebook section 3):
- `definition` files: one record per listed option (root, expiry, strike, call/put).
- `statistics` files: end-of-day summary values per option and exchange. stat_type 8 / 7 are
  the exchange's closing bid / offer (for SPXW, Cboe's 16:15 ET snapshot), 6 = cleared volume,
  9 = open interest (in file D it is the open interest at the close of the previous day),
  11 = last trade price. We keep the LAST record per (option, exchange, stat_type).

Raw files are licensed market data and are never committed; set OPRA_DATA_DIR to read them.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import pandas as pd

from volsurf import black76
from volsurf.forwards import Expiry_Forwards

New_York = ZoneInfo("America/New_York")
First_Date = dt.date(2025, 10, 24)
Last_Date = dt.date(2026, 6, 30)       # project window ends here (later dates reserved for other work)
Roots = ("SPXW", "NDXP")
Option_Symbol = re.compile(r"^(\w+)\s+(\d{6})([CP])(\d{8})$")
Stat_Names = {8: "bid", 7: "ask", 6: "volume", 9: "oi_prev", 11: "last"}
Placeholder_Ask = 1e5                  # PHLX posts 200,000.00 as "no offer"


def Raw_Folder() -> Path:
    """Folder holding the raw OPRA download jobs."""
    Default_Folder = Path.home() / "quantdesk-data" / "raw" / "opra"
    return Path(os.environ.get("OPRA_DATA_DIR", Default_Folder))


def File_Date(File_Path: Path) -> dt.date:
    """Trade date from a file name like opra-pillar-20251024.statistics.dbn.zst."""
    Name_Parts = File_Path.name.split("-")
    Date_Text = Name_Parts[2].split(".")[0]
    return dt.datetime.strptime(Date_Text, "%Y%m%d").date()


def Discover_Files(Top_Folder: Path | None = None) -> dict:
    """{(root, schema): {date: file}} from every job's metadata.json under the raw folder."""
    if Top_Folder is None:
        Top_Folder = Raw_Folder()

    Files = {}
    for Meta_File in sorted(Top_Folder.rglob("metadata.json")):
        # what this job holds
        Query = json.loads(Meta_File.read_text())["query"]
        Schema = Query["schema"]

        for Symbol in Query["symbols"]:
            Root = Symbol.split(".")[0]
            # one dict per root
            if (Root, Schema) not in Files:
                Files[(Root, Schema)] = {}
            Files_For_Root = Files[(Root, Schema)]

            # first file wins
            for File_Path in sorted(Meta_File.parent.glob(f"opra-pillar-*.{Schema}.dbn.zst")):
                Day = File_Date(File_Path)
                if Day not in Files_For_Root:
                    Files_For_Root[Day] = File_Path
    return Files


def Trading_Dates(Files, Root: str) -> list:
    """Dates that have both file types and fall inside the project window."""
    Dates = []
    for Day in Files[(Root, "definition")]:
        if Day in Files[(Root, "statistics")] and Day >= First_Date and Day <= Last_Date:
            Dates.append(Day)
    return sorted(Dates)


def Decode_File(File_Path: Path) -> pd.DataFrame:
    """Read one DBN file into a table, in the order records were received."""
    Store = db.DBNStore.from_file(File_Path)
    Table = Store.to_df(map_symbols=False, pretty_ts=False, price_type="float").reset_index()

    # remember file order
    Table["_pos"] = np.arange(len(Table))
    return Table.sort_values(["ts_recv", "_pos"], kind="stable")


def Read_Definitions(File_Path: Path, Root: str) -> pd.DataFrame:
    """One row per option: id, symbol, root, expiry, call/put, strike."""
    Records = Decode_File(File_Path).drop_duplicates("instrument_id", keep="last")

    # split the symbol
    Parts = Records["raw_symbol"].str.extract(Option_Symbol)
    Clean_Symbols = Records["raw_symbol"].str.replace(r"\s+", " ", regex=True)
    Expiries = pd.to_datetime("20" + Parts[1], format="%Y%m%d").dt.date
    Strikes = Parts[3].astype(np.int64).to_numpy() / 1000.0

    Table = pd.DataFrame({
        "instrument_id": Records["instrument_id"].to_numpy(),
        "symbol": Clean_Symbols.to_numpy(),
        "root": Parts[0].to_numpy(),
        "expiry": Expiries.to_numpy(),
        "cp": Parts[2].to_numpy(),
        "K": Strikes,
    })

    # only this root
    Is_Root = Table["root"] == Root
    return Table[Is_Root]


def Clean_Bids(Bids):
    """Bids that are not above zero become missing."""
    Cleaned = []
    for Bid in Bids:
        if Bid > 0:
            Cleaned.append(Bid)
        else:
            Cleaned.append(np.nan)
    return np.array(Cleaned, dtype=float)


def Clean_Asks(Asks):
    """Asks that are not above zero, or are the "no offer" placeholder, become missing."""
    Cleaned = []
    for Ask in Asks:
        if Ask > 0 and Ask < Placeholder_Ask:
            Cleaned.append(Ask)
        else:
            Cleaned.append(np.nan)
    return np.array(Cleaned, dtype=float)


def Read_Statistics(File_Path: Path) -> pd.DataFrame:
    """One row per option: best bid, best ask, total volume, open interest, last price."""
    Records = Decode_File(File_Path)

    # keep the stats we use
    Wanted = Records["stat_type"].isin(list(Stat_Names))
    Records = Records[Wanted]
    Records = Records.drop_duplicates(["instrument_id", "publisher_id", "stat_type"], keep="last")

    # one row per option and exchange
    Wide = Records.pivot_table(index=["instrument_id", "publisher_id"], columns="stat_type",
                               values=["price", "quantity"], aggfunc="last")
    By_Venue = pd.DataFrame(index=Wide.index)
    By_Venue["bid"] = Wide.get(("price", 8))
    By_Venue["ask"] = Wide.get(("price", 7))
    By_Venue["last"] = Wide.get(("price", 11))
    By_Venue["volume"] = Wide.get(("quantity", 6))
    By_Venue["oi_prev"] = Wide.get(("quantity", 9))
    By_Venue = By_Venue.reset_index()

    # drop bad quotes
    By_Venue["bid"] = Clean_Bids(By_Venue["bid"].tolist())
    By_Venue["ask"] = Clean_Asks(By_Venue["ask"].tolist())

    # combine exchanges: best bid, best ask, summed volume, one OI
    Groups = By_Venue.groupby("instrument_id")
    Combined = pd.DataFrame({
        "bid": Groups["bid"].max(),
        "ask": Groups["ask"].min(),
        "volume": Groups["volume"].sum(min_count=1),
        "oi_prev": Groups["oi_prev"].max(),
        "last": Groups["last"].max(),
        "n_venues": Groups["publisher_id"].nunique(),
    })
    return Combined.reset_index()


def Year_Fraction(Trade_Date: dt.date, Expiries) -> np.ndarray:
    """Years (ACT/365) from the 16:15 ET snapshot on the trade date to the 16:00 ET settlement."""
    Start = dt.datetime.combine(Trade_Date, dt.time(16, 15), New_York).timestamp()
    Seconds_Per_Year = 365.0 * 86400.0

    # settlement time per expiry
    End_Of = {}
    for Expiry in set(Expiries):
        End_Of[Expiry] = dt.datetime.combine(Expiry, dt.time(16, 0), New_York).timestamp()

    # years for each row
    Years = []
    for Expiry in Expiries:
        Years.append((End_Of[Expiry] - Start) / Seconds_Per_Year)
    return np.array(Years)


def Is_Missing(Value) -> bool:
    """True for NaN or None."""
    if Value is None:
        return True
    return math.isnan(Value)


def Two_Sided_And_Mid(Bids, Asks):
    """Whether each quote has a valid bid and ask, and its mid price."""
    Two_Sided = []
    Mids = []
    for Row in range(len(Bids)):
        Bid = Bids[Row]
        Ask = Asks[Row]
        # both sides, not crossed
        Is_Good = (not Is_Missing(Bid)) and (not Is_Missing(Ask)) and Ask >= Bid
        Two_Sided.append(Is_Good)
        if Is_Good:
            Mids.append(0.5 * (Bid + Ask))
        else:
            Mids.append(np.nan)
    return Two_Sided, Mids


def Drop_Impossible_Asks(Chain: pd.DataFrame) -> pd.DataFrame:
    """A call is worth less than DF*F and a put less than DF*K; asks at or above that are dropped."""
    Types = Chain["cp"].tolist()
    Discounts = Chain["DF"].tolist()
    Forwards = Chain["F"].tolist()
    Strikes = Chain["K"].tolist()
    Asks = Chain["ask"].tolist()
    Mids = Chain["mid"].tolist()
    Two_Sided = Chain["two_sided"].tolist()

    for Row in range(len(Types)):
        # no-arbitrage upper bound
        if Types[Row] == "C":
            Bound = Discounts[Row] * Forwards[Row]
        else:
            Bound = Discounts[Row] * Strikes[Row]

        # remove bad asks
        if Asks[Row] >= Bound:
            Asks[Row] = np.nan
            Mids[Row] = np.nan
            Two_Sided[Row] = False

    Chain["ask"] = np.array(Asks, dtype=float)
    Chain["mid"] = np.array(Mids, dtype=float)
    Chain["two_sided"] = Two_Sided
    return Chain


def Out_Of_The_Money(Types, Strikes, Forwards):
    """Calls at or above the forward and puts below it."""
    Flags = []
    for Row in range(len(Types)):
        if Types[Row] == "C":
            Flags.append(Strikes[Row] >= Forwards[Row])
        else:
            Flags.append(Strikes[Row] < Forwards[Row])
    return Flags


def Vols_For_Vega(Vols):
    """Use the implied vol where there is one, else 20%."""
    Sigmas = []
    for Vol in Vols:
        if np.isfinite(Vol):
            Sigmas.append(Vol)
        else:
            Sigmas.append(0.2)
    return np.array(Sigmas, dtype=float)


def Load_Day(Files, Root: str, Trade_Date: dt.date, Previous_Rate: float | None = None,
             Fixed_Rate: float | None = None):
    """Clean chain for one root and day: quotes, forward, implied vols. Returns (options, forwards)."""
    Definitions = Read_Definitions(Files[(Root, "definition")][Trade_Date], Root)
    Statistics = Read_Statistics(Files[(Root, "statistics")][Trade_Date])
    Chain = Definitions.merge(Statistics, on="instrument_id", how="left")

    # no closing quote on expiry day
    Not_Expired = Chain["expiry"] > Trade_Date
    Chain = Chain[Not_Expired].copy()
    Chain.insert(0, "date", Trade_Date)
    Chain["T"] = Year_Fraction(Trade_Date, Chain["expiry"].to_numpy())

    # valid quotes and mids
    Two_Sided, Mids = Two_Sided_And_Mid(Chain["bid"].tolist(), Chain["ask"].tolist())
    Chain["two_sided"] = Two_Sided
    Chain["mid"] = np.array(Mids, dtype=float)

    # forward per expiry
    Forwards = Expiry_Forwards(Chain, Previous_Rate, Fixed_Rate)
    Chain = Chain.merge(Forwards[["expiry", "F", "DF"]], on="expiry", how="left")
    Has_Forward = Chain["F"].notna()
    Chain = Chain[Has_Forward].copy()
    Chain = Drop_Impossible_Asks(Chain)

    # moneyness and OTM side
    Chain["k"] = np.log(Chain["K"] / Chain["F"])
    Chain["otm"] = Out_Of_The_Money(Chain["cp"].tolist(), Chain["K"].tolist(), Chain["F"].tolist())

    # implied vol and vega
    Is_Call = (Chain["cp"] == "C").to_numpy()
    Chain["iv"] = black76.Implied_Vol(Chain["mid"].to_numpy(), Chain["F"].to_numpy(), Chain["K"].to_numpy(),
                                      Chain["T"].to_numpy(), Chain["DF"].to_numpy(), Is_Call)
    Sigmas = Vols_For_Vega(Chain["iv"].to_numpy())
    Chain["vega"] = black76.Option_Vega_List(Chain["F"].to_numpy(), Chain["K"].to_numpy(), Chain["T"].to_numpy(),
                                             Sigmas, Chain["DF"].to_numpy())
    Chain["iv_spread"] = (Chain["ask"] - Chain["bid"]) / Chain["vega"]

    # label the forwards
    Forwards.insert(0, "date", Trade_Date)
    Forwards.insert(1, "root", Root)

    Columns = ["date", "root", "symbol", "expiry", "T", "cp", "K", "bid", "ask", "mid", "last", "volume",
               "oi_prev", "n_venues", "two_sided", "F", "DF", "k", "otm", "iv", "vega", "iv_spread"]
    return Chain[Columns].reset_index(drop=True), Forwards
