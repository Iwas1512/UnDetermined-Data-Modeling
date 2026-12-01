"""Writes notebooks/final_analyses.ipynb (the analyses planned in Section 8 of the progress report).

Run:  python scripts/build_final_notebook.py
      jupyter nbconvert --to notebook --execute --inplace notebooks/final_analyses.ipynb
"""

from pathlib import Path

import nbformat as nbf

Repo_Folder = Path(__file__).resolve().parents[1]
Cells = []


def Add_Markdown(Text):
    """Add a text cell to the notebook."""
    Cells.append(nbf.v4.new_markdown_cell(Text.strip()))


def Add_Code(Text):
    """Add a code cell to the notebook."""
    Cells.append(nbf.v4.new_code_cell(Text.strip()))


Add_Markdown(r"""
# Reading the Market's Volatility Forecast: final analyses

CS 418 Project · Team UIC Traders · follows `progress_report.ipynb`

This notebook finishes the plan from Section 8 of the progress report. It only uses the tables in `data/processed/`, so it runs
right after cloning the repo. Figures are also saved to `figures/`.

| Plan item | Section | Status |
|---|---|---|
| Predict **how much** IV is too high, not just yes/no | F1, F2 | done |
| PCA of daily surface changes; cluster whole days | F3, F4 | done |
| One surface across all expiries (SSVI) | F5 | done |
| Volatility from 5-minute futures prices | — | **not done** (no data) |
| Interactive page v2 | `app/surface_viewer.html` | updated |

**Words used.** *IV* (implied volatility) is the size of move an option's price predicts. *RV* (realized volatility) is how much
the index actually moved. A *point* is one percentage point of volatility. In the tables and charts, *tenor* means days to expiry.
""")

Add_Code(r'''
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.optimize import least_squares

# find the repo folder
if Path.cwd().name == "notebooks":
    Repo_Folder = Path.cwd().parent
else:
    Repo_Folder = Path.cwd()
sys.path.insert(0, str(Repo_Folder / "src"))
from volsurf import svi

# folders and names
Data_Folder = Repo_Folder / "data" / "processed"
Figure_Folder = Repo_Folder / "figures"
Figure_Folder.mkdir(exist_ok=True)
Roots = ["SPXW", "NDXP"]
Short_Name = {"SPXW": "SPX", "NDXP": "NDX"}
Svi_Columns = ["a", "b", "rho", "m", "s"]

# chart colors and style
Index_Color = {"SPXW": "#2a78d6", "NDXP": "#eb6834"}
Palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
Ink = "#0b0b0b"
Muted = "#6b6a66"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9b8b3", "axes.labelcolor": Ink,
    "xtick.color": Muted, "ytick.color": Muted, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.8,
    "lines.linewidth": 2.0, "axes.axisbelow": True, "legend.frameon": False, "date.converter": "concise", "figure.facecolor": "white", "axes.facecolor": "white",
})
pd.set_option("display.width", 140, "display.max_columns", 20, "display.precision", 4)

# load the tables
Fits = {}
for Root in Roots:
    Fits[Root] = pd.read_parquet(Data_Folder / f"svi_{Root}.parquet")
Daily = pd.read_parquet(Data_Folder / "daily.parquet")
Samples = pd.read_parquet(Data_Folder / "samples.parquet")
Rng = np.random.default_rng(0)   # fixed random seed


def Newey_West_T(Values, Lags):
    """t-statistic of the mean, with a Newey-West standard error (for overlapping windows)."""
    Values = np.asarray(Values, float)
    Count = len(Values)
    Mean = Values.mean()

    # distance from the mean
    Deviations = []
    for Value in Values:
        Deviations.append(Value - Mean)
    Deviations = np.array(Deviations)

    # variance plus lag terms
    Variance = np.dot(Deviations, Deviations) / Count
    for Lag in range(1, Lags + 1):
        Weight = 1 - Lag / (Lags + 1)
        Variance = Variance + 2 * Weight * np.dot(Deviations[Lag:], Deviations[:-Lag]) / Count
    return Mean / np.sqrt(Variance / Count)


def Ols_Hac(Y, X, Lags):
    """Least-squares coefficients and their t-statistics, with Newey-West (Bartlett) standard errors."""
    # add an intercept column
    X = np.column_stack([np.ones(len(Y)), X])
    Y = np.asarray(Y, float)

    # ordinary least squares
    X_T = np.transpose(X)
    Xtx_Inverse = np.linalg.inv(np.matmul(X_T, X))
    Coefs = np.matmul(np.matmul(Xtx_Inverse, X_T), Y)
    Fitted = np.matmul(X, Coefs)

    # each row times its residual
    Scaled_Rows = []
    for Row in range(len(Y)):
        Residual = Y[Row] - Fitted[Row]
        Scaled_Row = []
        for Col in range(X.shape[1]):
            Scaled_Row.append(X[Row][Col] * Residual)
        Scaled_Rows.append(Scaled_Row)
    Scaled = np.array(Scaled_Rows)

    # middle of the sandwich
    Middle = np.matmul(np.transpose(Scaled), Scaled)
    for Lag in range(1, Lags + 1):
        Cross = np.matmul(np.transpose(Scaled[Lag:]), Scaled[:-Lag])
        Weight = 1 - Lag / (Lags + 1)
        Middle = Middle + Weight * (Cross + np.transpose(Cross))

    # standard errors and t
    Covariance = np.matmul(np.matmul(Xtx_Inverse, Middle), Xtx_Inverse)
    T_Stats = []
    for Position in range(len(Coefs)):
        Standard_Error = np.sqrt(Covariance[Position][Position])
        T_Stats.append(Coefs[Position] / Standard_Error)
    return Coefs, np.array(T_Stats)


print(f"{len(Samples):,} (index, date, expiry) samples; {Daily['date'].nunique()} trading days")
''')

# ---------------- F1
Add_Markdown(r"""
## F1. Predicting *how much* IV is too high

ML 2/3 in the progress report only predicted yes/no: "was IV too high?" Now we predict how far off it was:

$$y = \ln(RV / IV)$$

Below 0 means IV was too high. For example, $y = -0.10$ means the actual move was about 10% smaller than predicted.

**Models:** three simple baselines (always 0, always the training average, a straight line on days to expiry and index), plus ridge
regression, Huber regression and a random forest, all with the same 12 features as ML 2/3.

**Testing:** we test on one month at a time and train only on options that don't overlap that month. We score each model two
ways: R² (below 0 means worse than guessing the average), and whether it ranks each day's expiry dates in the right order.

**A catch:** even when IV is exactly right, $y$ is negative on average, and more so for short options (F2 explains why). So we
also score the ranking against the **excess premium**: $y$ minus the value it would have if IV were exactly right.
""")

Add_Code(r'''
def Is_Ndx_Flags(Root_Column):
    """1 for NDX rows, 0 for SPX rows."""
    Flags = []
    for Root in Root_Column:
        if Root == "NDXP":
            Flags.append(1)
        else:
            Flags.append(0)
    return Flags


def Trading_Calendar(Root):
    """{date: position} in one index's sorted list of trading days."""
    Is_Root = Daily["root"] == Root
    Dates = sorted(Daily.loc[Is_Root, "date"])
    Position_Of = {}
    for Position in range(len(Dates)):
        Position_Of[Dates[Position]] = Position
    return Position_Of


# keep positive realized variance
Has_Realized = Samples["rv_total_var"] > 0
Model_Data = Samples[Has_Realized].copy()

# target: log vol ratio
Model_Data["y"] = 0.5 * np.log(Model_Data["rv_total_var"] / Model_Data["iv_total_var"])

# feature columns
Model_Data["log_days"] = np.log(Model_Data["days"])
Model_Data["log_iv_rv21"] = np.log(Model_Data["atm_iv"] / Model_Data["rv21"])
Model_Data["rv5_over_rv21"] = Model_Data["rv5"] / Model_Data["rv21"]
Model_Data["term_slope"] = Model_Data["iv30"] - Model_Data["iv7"]
Model_Data["skew_norm"] = Model_Data["atm_skew"] * np.sqrt(Model_Data["T"])
Model_Data["is_ndx"] = Is_Ndx_Flags(Model_Data["root"])
Features = ["log_days", "atm_iv", "log_iv_rv21", "rv5_over_rv21", "ret5", "ret21", "drawdown21",
            "term_slope", "skew30", "skew_norm", "pc_oi", "is_ndx"]
Model_Data = Model_Data.dropna(subset=Features + ["y"]).reset_index(drop=True)
Model_Data["month"] = pd.to_datetime(Model_Data["date"]).dt.to_period("M")

# trading days to expiry = number of daily returns in the realized window (position difference in each index's
# trading calendar, so exchange holidays are not counted)
Calendar = {}
for Root in Roots:
    Calendar[Root] = Trading_Calendar(Root)
Day_Counts = []
for Root, Trade_Date, Expiry in zip(Model_Data["root"], Model_Data["date"], Model_Data["expiry"]):
    Day_Counts.append(Calendar[Root][Expiry] - Calendar[Root][Trade_Date])
Model_Data["n_days"] = Day_Counts

# E[y] under fair pricing, see F2
Model_Data["null_y"] = 0.5 * (special.digamma(Model_Data["n_days"] / 2) + np.log(2 / Model_Data["n_days"]))
Model_Data["excess"] = Model_Data["y"] - Model_Data["null_y"]
print(f"{len(Model_Data):,} samples; y mean {Model_Data['y'].mean():+.3f}, median {Model_Data['y'].median():+.3f}, "
      f"sd {Model_Data['y'].std():.3f}")
''')

Add_Code(r'''
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Model_Names = ["Baseline: zero (IV unbiased)", "Baseline: training mean", "Baseline: tenor + index (linear)",
               "Ridge, all features", "Huber, all features", "Random forest, all features"]
Model_Columns = {"Baseline: tenor + index (linear)": ["log_days", "is_ndx"], "Ridge, all features": Features,
                 "Huber, all features": Features, "Random forest, all features": Features}


def Make_Model(Name):
    """A fresh, untrained model."""
    if Name == "Baseline: tenor + index (linear)":
        return LinearRegression()
    if Name == "Ridge, all features":
        return make_pipeline(StandardScaler(), Ridge(alpha=10))
    if Name == "Huber, all features":
        return make_pipeline(StandardScaler(), HuberRegressor(alpha=1, max_iter=2000))
    return RandomForestRegressor(300, min_samples_leaf=50, max_features=0.5, random_state=0, n_jobs=1)


def Split_For_Month(Month):
    """Test rows = this month. Train rows = rows whose [trade date, expiry] window does not overlap the month."""
    First_Day = Month.start_time.date()
    Last_Day = Month.end_time.date()
    Is_Test = []
    Is_Train = []
    for Row_Month, Trade_Date, Expiry in zip(Model_Data["month"], Model_Data["date"], Model_Data["expiry"]):
        In_Month = Row_Month == Month
        Is_Test.append(In_Month)
        Is_Train.append((not In_Month) and (Expiry < First_Day or Trade_Date > Last_Day))
    return Is_Test, Is_Train


def True_Positions(Flags):
    """Positions where the flag is True."""
    Positions = []
    for Position in range(len(Flags)):
        if Flags[Position]:
            Positions.append(Position)
    return Positions


# empty prediction columns
Predictions = {}
for Name in Model_Names:
    Predictions[Name] = np.full(len(Model_Data), np.nan)

# purged leave-one-month-out
for Month in sorted(Model_Data["month"].unique()):
    Is_Test, Is_Train = Split_For_Month(Month)
    Test_Positions = True_Positions(Is_Test)
    Train_Target = Model_Data.loc[Is_Train, "y"]

    for Name in Model_Names:
        if Name == "Baseline: zero (IV unbiased)":
            for Position in Test_Positions:
                Predictions[Name][Position] = 0.0
        elif Name == "Baseline: training mean":
            Train_Mean = Train_Target.mean()
            for Position in Test_Positions:
                Predictions[Name][Position] = Train_Mean
        else:
            # fit and predict
            Columns = Model_Columns[Name]
            Model = Make_Model(Name)
            Model.fit(Model_Data.loc[Is_Train, Columns], Train_Target)
            Values = Model.predict(Model_Data.loc[Is_Test, Columns])
            for J in range(len(Test_Positions)):
                Predictions[Name][Test_Positions[J]] = Values[J]


def Cross_Section_Rank(Prediction, Outcome_Column):
    """Mean over (index, date) of the Spearman correlation between the prediction and the outcome across that
    date's expiries, with a 95% bootstrap interval over dates."""
    With_Prediction = Model_Data.copy()
    With_Prediction["p"] = Prediction

    # one correlation per date
    Correlations = []
    for Key, Group in With_Prediction.groupby(["root", "date"]):
        if len(Group) >= 5 and Group["p"].nunique() > 1:
            Correlations.append(stats.spearmanr(Group["p"], Group[Outcome_Column])[0])
    if len(Correlations) == 0:
        return np.nan, np.nan, np.nan
    Correlations = np.array(Correlations)

    # resample dates 500 times
    Draws = Rng.integers(0, len(Correlations), size=(500, len(Correlations)))
    Boot_Means = []
    for Draw in Draws:
        Picked = []
        for Position in Draw:
            Picked.append(Correlations[Position])
        Boot_Means.append(np.mean(Picked))
    Low, High = np.percentile(Boot_Means, [2.5, 97.5])
    return Correlations.mean(), Low, High


# spread of the outcome
Actual = Model_Data["y"].to_numpy()
Actual_Mean = Actual.mean()
Spread_Squares = []
for Value in Actual:
    Spread_Squares.append((Value - Actual_Mean) * (Value - Actual_Mean))
Total_Sum_Squares = np.sum(Spread_Squares)

# score every model
Rank_Results = {"raw y": {}, "excess": {}}
Rows = []
for Name in Model_Names:
    Prediction = Predictions[Name]
    Rank_Results["raw y"][Name] = Cross_Section_Rank(Prediction, "y")
    Rank_Results["excess"][Name] = Cross_Section_Rank(Prediction, "excess")

    # error measures
    Absolute_Errors = []
    Squared_Errors = []
    for Position in range(len(Actual)):
        Error = Prediction[Position] - Actual[Position]
        Absolute_Errors.append(abs(Error))
        Squared_Errors.append(Error * Error)
    Row = {"model": Name, "MAE": np.mean(Absolute_Errors), "out-of-sample R2": 1 - np.sum(Squared_Errors) / Total_Sum_Squares}

    # ranking columns
    for Label in Rank_Results:
        Rho, Low, High = Rank_Results[Label][Name]
        Row[f"rank corr. vs {Label}"] = Rho
        if np.isnan(Rho):
            Row[f"95% CI ({Label})"] = ""
        else:
            Row[f"95% CI ({Label})"] = f"[{Low:+.2f}, {High:+.2f}]"
    Rows.append(Row)

F1_Table = pd.DataFrame(Rows).set_index("model")
display(F1_Table.round(3))
''')

Add_Code(r'''
# Per-month view: R2 within each test month, relative to that month's own mean (how well the model ranks within the month)
Compared_Models = ["Baseline: training mean", "Baseline: tenor + index (linear)", "Ridge, all features", "Random forest, all features"]


def Short_Model_Name(Name):
    """'Baseline: tenor + index (linear)' -> 'tenor + index (linear)'; 'Ridge, all features' -> 'Ridge'."""
    Before_Comma = Name.split(",")[0]
    return Before_Comma.replace("Baseline: ", "")


def R_Squared_Within(Predicted, Month_Actual):
    """1 - squared error / spread around the month's own mean."""
    Month_Mean = Month_Actual.mean()
    Error_Squares = []
    Spread_Squares = []
    for Position in range(len(Month_Actual)):
        Error = Predicted[Position] - Month_Actual[Position]
        Error_Squares.append(Error * Error)
        Spread = Month_Actual[Position] - Month_Mean
        Spread_Squares.append(Spread * Spread)
    return 1 - np.sum(Error_Squares) / np.sum(Spread_Squares)


Month_Rows = []
for Month in sorted(Model_Data["month"].unique()):
    # rows in this month
    In_Month = []
    for Row_Month in Model_Data["month"]:
        In_Month.append(Row_Month == Month)
    Test_Positions = True_Positions(In_Month)
    Month_Actual = []
    for Position in Test_Positions:
        Month_Actual.append(Actual[Position])
    Month_Actual = np.array(Month_Actual)

    Row = {"month": str(Month), "n": len(Test_Positions), "mean y": Month_Actual.mean()}
    for Name in Compared_Models:
        Month_Predicted = []
        for Position in Test_Positions:
            Month_Predicted.append(Predictions[Name][Position])
        Row[Short_Model_Name(Name)] = R_Squared_Within(Month_Predicted, Month_Actual)
    Month_Rows.append(Row)

pd.DataFrame(Month_Rows).set_index("month").round(3)
''')

Add_Code(r'''
Fig, Axes = plt.subplots(1, 2, figsize=(12, 3.8))
Order = list(F1_Table.index)
Bar_Colors = [Muted, Muted, Palette[2], Index_Color["SPXW"], Index_Color["SPXW"], Palette[6]]

# left: R squared (first model on top)
Axes[0].barh(list(reversed(Order)), list(reversed(F1_Table["out-of-sample R2"].tolist())),
             color=list(reversed(Bar_Colors)), height=0.6)
Axes[0].axvline(0, color=Ink, lw=0.8)
Axes[0].set_title("Out-of-sample R² (purged leave-one-month-out)")
Axes[0].set_xlabel("R² (below 0 = worse than the overall mean)")

# right: models that rank
Ranked = []
for Name in Order:
    if not np.isnan(Rank_Results["raw y"][Name][0]):
        Ranked.append(Name)
Ranked = list(reversed(Ranked))
Positions = np.arange(len(Ranked))
Bar_Sets = [(0.19, "raw y", "#b9b8b3", "vs raw log(RV/IV)"), (-0.19, "excess", Index_Color["SPXW"], "vs excess premium")]
for Offset, Label, Color, Legend_Name in Bar_Sets:
    Bar_Positions = []
    Rhos = []
    Left_Errors = []
    Right_Errors = []
    for Position in range(len(Ranked)):
        Rho, Low, High = Rank_Results[Label][Ranked[Position]]
        Bar_Positions.append(Positions[Position] + Offset)
        Rhos.append(Rho)
        Left_Errors.append(Rho - Low)
        Right_Errors.append(High - Rho)
    Axes[1].barh(Bar_Positions, Rhos, xerr=[Left_Errors, Right_Errors], color=Color, height=0.36, label=Legend_Name,
                 error_kw={"ecolor": Ink, "lw": 1})
Axes[1].set_yticks(Positions, Ranked)
Axes[1].axvline(0, color=Ink, lw=0.8)
Axes[1].set_title("Ranking tenors on each date (Spearman, 95% CI)")
Axes[1].set_xlabel("rank correlation of the prediction with the outcome")
Axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
plt.tight_layout()
Fig.savefig(Figure_Folder / "f1_premium_regression.png", bbox_inches="tight")
plt.show()
''')

Add_Markdown(r"""
**Result.**
- **No model works.** Every R² is below 0, and the models with market features do worse than the simple straight line.
- **The ranking only looks good because of the catch.** Against raw $y$ the ranking correlation is about +0.17; against the
  excess premium it is about 0.
- So these features can't tell us *when* options are overpriced, or *which* expiry date is most overpriced on a given day.
""")

# ---------------- F2
Add_Markdown(r"""
## F2. Which options are overpriced on average? (H3)

As Viz 5 showed, a fair prediction is "too high" more than half the time, so $y$ is below 0 even when IV is fair. Assuming normal
daily returns, we can calculate this **fair-pricing value**: about −0.64 for a 1-day option and −0.02 for a one-month option.
What is left after subtracting it is the **excess premium**.

That calculation assumes volatility stays constant, which can make options look more overpriced than they are. So we also
report the **variance ratio**, RV² ÷ IV², which averages 1 when IV is fair. Below 1 means IV was too high.

Error bars use a **block bootstrap**: we resample whole stretches of days instead of single days, because neighbouring days
share almost the same future.
""")

Add_Code(r'''
Model_Data["var_ratio"] = Model_Data["rv_total_var"] / Model_Data["iv_total_var"]
Model_Data["tenor"] = pd.cut(Model_Data["days"], [0, 3.5, 8.5, 15.5, 31.5, 61.5, 400],
                             labels=["1-3d", "4-8d", "9-15d", "16-31d", "32-61d", "62d+"])


def Block_Bootstrap_Interval(Group, Column, Root, Repeats=2000):
    """95% interval of the bucket mean from a circular moving-block bootstrap over trade dates.

    Dates stay on the trading calendar (from the bucket's first to its last pricing date) so that a block is a run
    of consecutive days. Block length = median trading days to expiry, capped at 42 days and at half the bucket's span.
    """
    # day number of each row
    Positions = []
    for Trade_Date in Group["date"]:
        Positions.append(Calendar[Root][Trade_Date])
    First = min(Positions)
    for Position in range(len(Positions)):
        Positions[Position] = Positions[Position] - First
    Day_Count = max(Positions) + 1

    # sum and count per day
    Sums = []
    Counts = []
    for Day in range(Day_Count):
        Sums.append(0.0)
        Counts.append(0.0)
    Values = Group[Column].tolist()
    for Position in range(len(Positions)):
        Day = Positions[Position]
        Sums[Day] = Sums[Day] + Values[Position]
        Counts[Day] = Counts[Day] + 1.0

    # block length
    Block = Group["n_days"].median()
    Cap = min(len(Calendar[Root]) // 4, Day_Count // 2)
    if Block < 1:
        Block = 1
    if Block > Cap:
        Block = Cap
    Block = int(Block)

    # random block starts
    Blocks_Needed = int(np.ceil(Day_Count / Block))
    Starts = Rng.integers(0, Day_Count, size=(Repeats, Blocks_Needed))

    Ratios = []
    for Repeat in range(Repeats):
        # chain blocks of days
        Picked = []
        for Start in Starts[Repeat]:
            for Step in range(Block):
                Picked.append((Start + Step) % Day_Count)
        Picked = Picked[:Day_Count]

        # mean of the resample
        Picked_Sums = []
        Picked_Counts = []
        for Day in Picked:
            Picked_Sums.append(Sums[Day])
            Picked_Counts.append(Counts[Day])
        Ratios.append(np.sum(Picked_Sums) / np.sum(Picked_Counts))

    Low, High = np.percentile(Ratios, [2.5, 97.5])
    return Block, Low, High


def Sd_If_Fair(Group):
    """Spread of y we would expect if implied vol were exactly right."""
    return np.sqrt(special.polygamma(1, Group["n_days"] / 2).mean() / 4 + Group["null_y"].var())


Rows = []
for Root in Roots:
    Is_Root = Model_Data["root"] == Root
    for Tenor, Group in Model_Data[Is_Root].groupby("tenor", observed=True):
        Block, Low, High = Block_Bootstrap_Interval(Group, "excess", Root)
        Unused_Block, Vr_Low, Vr_High = Block_Bootstrap_Interval(Group, "var_ratio", Root)
        Mean_Excess = Group["excess"].mean()
        Rows.append({"index": Short_Name[Root], "tenor": Tenor, "samples": len(Group), "dates": Group["date"].nunique(),
                     "block (days)": Block, "raw log(RV/IV)": Group["y"].mean(),
                     "fair-pricing value": Group["null_y"].mean(), "sd of y": Group["y"].std(),
                     "sd of y if fair": Sd_If_Fair(Group),
                     "excess premium": Mean_Excess, "CI low": Low, "CI high": High,
                     "implied above fair by (%)": (np.exp(-Mean_Excess) - 1) * 100,
                     "variance ratio": Group["var_ratio"].mean(), "VR low": Vr_Low, "VR high": Vr_High})
F2_Table = pd.DataFrame(Rows).set_index(["index", "tenor"])

# save for the viewer
Premium_Table = F2_Table.reset_index()
Premium_Table["tenor"] = Premium_Table["tenor"].astype(str)
Premium_Table.to_parquet(Data_Folder / "premium_by_tenor.parquet", index=False)
display(F2_Table[["samples", "dates", "block (days)", "raw log(RV/IV)", "fair-pricing value", "excess premium", "CI low", "CI high", "implied above fair by (%)"]].round(3))
display(F2_Table[["sd of y", "sd of y if fair", "variance ratio", "VR low", "VR high"]].round(3))


def Percent_Above_Fair(Log_Excess_Values):
    """Log excess -> implied vol above fair, in %."""
    Percents = []
    for Value in Log_Excess_Values:
        Percents.append((np.exp(-Value) - 1) * 100)
    return Percents


Fig, Axes = plt.subplots(1, 2, figsize=(12, 3.8))
Index_Names = ["SPX", "NDX"]
for Number in range(len(Index_Names)):
    Name = Index_Names[Number]
    Table = F2_Table.loc[Name]

    # shift dots sideways
    X_Values = []
    for Position in range(len(Table)):
        X_Values.append(Position + (Number - 0.5) * 0.22)
    if Name == "SPX":
        Color = Index_Color["SPXW"]
    else:
        Color = Index_Color["NDXP"]

    # left: excess premium
    Middle = Percent_Above_Fair(Table["excess premium"])
    Upper = Percent_Above_Fair(Table["CI low"])
    Lower = Percent_Above_Fair(Table["CI high"])
    Down_Errors = []
    Up_Errors = []
    for Position in range(len(Middle)):
        Down_Errors.append(Middle[Position] - Lower[Position])
        Up_Errors.append(Upper[Position] - Middle[Position])
    Axes[0].errorbar(X_Values, Middle, yerr=[Down_Errors, Up_Errors], fmt="o", ms=7, color=Color, lw=1.5, capsize=0, label=Name)

    # right: variance ratio
    Ratio = Table["variance ratio"].tolist()
    Ratio_Low = Table["VR low"].tolist()
    Ratio_High = Table["VR high"].tolist()
    Down_Errors = []
    Up_Errors = []
    for Position in range(len(Ratio)):
        Down_Errors.append(Ratio[Position] - Ratio_Low[Position])
        Up_Errors.append(Ratio_High[Position] - Ratio[Position])
    Axes[1].errorbar(X_Values, Table["variance ratio"], yerr=[Down_Errors, Up_Errors],
                     fmt="o", ms=7, color=Color, lw=1.5, capsize=0, label=Name)

# axes and labels
Axes[0].axhline(0, color=Ink, lw=0.8)
Axes[1].axhline(1, color=Ink, lw=0.8)
for Ax in Axes:
    Ax.set_xticks(range(len(Table)), Table.index)
    Ax.set_xlabel("days to expiry")
Axes[0].set_ylabel("implied vol above fair (%)")
Axes[0].set_title("Excess premium vs the constant-vol null (95% block CI)")
Axes[1].set_ylabel("mean realized / implied variance")
Axes[1].set_title("Variance ratio, 1 = fair (95% block CI)")
Axes[0].legend()
plt.tight_layout()
Fig.savefig(Figure_Folder / "f2_excess_premium.png", bbox_inches="tight")
plt.show()
''')

Add_Markdown(r"""
**Result.**
- **Options with 1–3 days left are fairly priced.**
- **SPX options with 16–61 days left are about 13–14% overpriced**, and their error bars exclude zero. At 4–15 days the error
  bars still include zero. The variance ratio agrees (79–84%), but its error bars exclude 1 only from 32 days out.
- **NDX shows no clear overpricing.** Every error bar includes zero, and its variance ratio is close to 1 (0.93–1.03 beyond 3 days).
- **Caveat:** 8 months gives few independent outcomes for long options, so their error bars are rough.
""")

# ---------------- F3
Add_Markdown(r"""
## F3. How does the surface move each day? (PCA)

We read each day's surface at 25 points (5 expiries from 7 to 90 days × 5 strikes) and run PCA on the day-to-day changes,
separately for SPX and NDX.
""")

Add_Code(r'''
Grid_Years = [7 / 365, 14 / 365, 30 / 365, 60 / 365, 90 / 365]   # 5 tenors
Grid_X = [-1.5, -1.0, -0.5, 0.0, 0.5]                          # 5 strikes, in standard deviations


def Surface_Vector(Day_Fits):
    """25 implied vols (5 tenors x 5 strikes) for one day, or None if its expiries do not cover the tenors."""
    Day_Fits = Day_Fits.sort_values("T")
    Fitted_Years = Day_Fits["T"].to_numpy()
    All_Params = Day_Fits[Svi_Columns].to_numpy(float)
    if Grid_Years[0] < Fitted_Years[0] or Grid_Years[-1] > Fitted_Years[-1]:
        return None

    Vector = []
    for Years in Grid_Years:
        Root_Years = np.sqrt(Years)
        for X in Grid_X:
            K = X * 0.15 * Root_Years
            # variance on each smile
            Variances = []
            for Params in All_Params:
                Variances.append(svi.Svi_Total_Variance(Params, K, Square_By_Multiplying=True))
            # interpolate in maturity
            Variance = np.interp(Years, Fitted_Years, Variances)
            if Variance < 1e-12:
                Variance = 1e-12
            Vector.append(np.sqrt(Variance / Years))
    return Vector


# one row per day
Surface_Grid = {}
for Root in Roots:
    Vectors = {}
    for Trade_Date, Day_Fits in Fits[Root].groupby("date"):
        Vector = Surface_Vector(Day_Fits)
        if Vector is not None:
            Vectors[Trade_Date] = Vector
    Surface_Grid[Root] = pd.DataFrame.from_dict(Vectors, orient="index").sort_index()
    print(f"{Short_Name[Root]}: {len(Surface_Grid[Root])} daily surfaces on the 5x5 grid")

from sklearn.decomposition import PCA


def Component_Grid(Component):
    """25 numbers -> 5 rows (tenors) of 5 numbers (strikes)."""
    Grid = []
    for Tenor in range(len(Grid_Years)):
        Row = []
        for Strike in range(len(Grid_X)):
            Row.append(Component[Tenor * len(Grid_X) + Strike])
        Grid.append(Row)
    return Grid


def Component_Sign(Grid, Number):
    """+1 or -1, so that each component points the same way for both indexes."""
    if Number == 0:
        # level: ATM column sums up
        Atm_Column = []
        for Row in Grid:
            Atm_Column.append(Row[3])
        Direction = np.sum(Atm_Column)
    elif Number == 1:
        # term: short ATM above long
        Direction = Grid[0][3] - Grid[-1][3]
    else:
        # skew: 7-day put wing up
        Direction = Grid[0][0] - Grid[0][-1]
    return np.sign(Direction)


Pca_Models = {}
Fig, Axes = plt.subplots(2, 3, figsize=(12, 6.2))
for Row_Number in range(len(Roots)):
    Root = Roots[Row_Number]
    Daily_Changes = Surface_Grid[Root].diff().dropna() * 100
    Pca = PCA(5).fit(Daily_Changes)
    Pca_Models[Root] = Pca

    # share of variance
    Percents = []
    for Share in Pca.explained_variance_ratio_:
        Percents.append(Share * 100)
    print(f"{Short_Name[Root]}: variance explained by PC1-5 = {np.round(np.array(Percents), 1)} %")

    for Number in range(3):
        Grid = Component_Grid(Pca.components_[Number])
        Sign = Component_Sign(Grid, Number)
        Ax = Axes[Row_Number, Number]

        # one line per tenor
        for Tenor in range(len(Grid_Years)):
            Flipped = []
            for Value in Grid[Tenor]:
                Flipped.append(Value * Sign)
            Line_Color = plt.cm.Blues(0.35 + 0.65 * Tenor / (len(Grid_Years) - 1))
            Ax.plot(Grid_X, Flipped, color=Line_Color, lw=1.8, label=f"{int(Grid_Years[Tenor] * 365)}d")
        Ax.axhline(0, color=Ink, lw=0.6)
        Ax.set_title(f"{Short_Name[Root]} PC{Number + 1}: {Pca.explained_variance_ratio_[Number]:.1%} of variance")
        Ax.set_xlabel("standardized moneyness")
        Ax.set_xticks(Grid_X)
Axes[0, 0].legend(fontsize=7.5, ncol=2)
plt.tight_layout()
Fig.savefig(Figure_Folder / "f3_pca.png", bbox_inches="tight")
plt.show()
''')

Add_Markdown(r"""
**Result.** Three patterns explain about 99% of the daily changes:
- **PC1 (~95%):** the whole surface moves up or down, about 3× more at 7 days than at 90 days.
- **PC2 (~3%):** short-term IV moves against long-term IV.
- **PC3 (<1%):** short-term smiles change shape.

So each day's change is almost one number, the overall level, and that level is already in the price. This is why market
features help so little in F1.
""")

# ---------------- F4
Add_Markdown(r"""
## F4. Calm days and stressed days (clustering)

Here each **day** is one data point: the 25 numbers from F3, divided by that day's 30-day IV so only the shape counts. We
cluster the days with k-means (k picked by silhouette score). Then we check whether the cluster helps predict the next 30 days'
volatility beyond 30-day IV:

$$RV_{\text{next 30 days}} = a + b \cdot IV_{30} + c \cdot \text{stressed}$$

The t-statistics are adjusted for overlapping 30-day windows (Newey–West).
""")

Add_Code(r'''
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

Atm_7_Column = 3                     # 7-day ATM point
Atm_30_Column = 2 * len(Grid_X) + 3  # 30-day ATM point
Atm_90_Column = 4 * len(Grid_X) + 3  # 90-day ATM point


def Divide_By_Atm(Grid_Values):
    """Divide each day's 25 vols by its 30-day ATM vol, so only the shape is left."""
    Rows = []
    for Row in Grid_Values:
        Atm = Row[Atm_30_Column]
        New_Row = []
        for Value in Row:
            New_Row.append(Value / Atm)
        Rows.append(New_Row)
    return np.array(Rows)


Regimes = {}
for Root in Roots:
    Shapes = Divide_By_Atm(Surface_Grid[Root].to_numpy())

    # silhouette for k = 2..5
    Silhouette = {}
    for K in range(2, 6):
        Cluster_Labels = KMeans(K, n_init=20, random_state=0).fit_predict(Shapes)
        Silhouette[K] = silhouette_score(Shapes, Cluster_Labels)
    Best_K = 2
    for K in Silhouette:
        if Silhouette[K] > Silhouette[Best_K]:
            Best_K = K
    Cluster_Labels = KMeans(Best_K, n_init=20, random_state=0).fit_predict(Shapes)

    # attach to daily table
    Is_Root = Daily["root"] == Root
    Root_Days = Daily[Is_Root].set_index("date").loc[Surface_Grid[Root].index].copy()
    Root_Days["regime"] = Cluster_Labels

    # name regimes by 7d-vs-90d slope: the regime with the most inverted term structure is "stress"
    Slopes = []
    for Row in Shapes:
        Slopes.append(Row[Atm_7_Column] - Row[Atm_90_Column])
    Mean_Slope = pd.Series(Slopes).groupby(Cluster_Labels).mean()
    Stress_Cluster = Mean_Slope.idxmax()
    Names = {}
    for Cluster in Mean_Slope.index:
        if Cluster == Stress_Cluster:
            Names[Cluster] = "stress (inverted)"
        else:
            Names[Cluster] = "calm (upward)"
    Root_Days["regime_name"] = Root_Days["regime"].map(Names)
    Regimes[Root] = Root_Days

    # print and show
    Rounded = {}
    for K in Silhouette:
        Rounded[K] = round(Silhouette[K], 3)
    print(f"{Short_Name[Root]}: silhouette by k {Rounded} -> k = {Best_K}")
    Summary = Root_Days.groupby("regime_name").agg(days=("iv30", "size"), iv30=("iv30", "mean"), skew30=("skew30", "mean"),
                                                   ret21=("ret21", "mean"), rv30_fwd=("rv30_fwd", "mean"))
    display(Summary.round(3))

    # does the regime add to IV30?
    Usable = Root_Days.dropna(subset=["rv30_fwd", "iv30"])
    Stress_Flag = []
    for Name in Usable["regime_name"]:
        if Name == "stress (inverted)":
            Stress_Flag.append(1.0)
        else:
            Stress_Flag.append(0.0)
    Stress_Flag = np.array(Stress_Flag)
    Coefs_0, T_Stats_0 = Ols_Hac(Usable["rv30_fwd"], Usable[["iv30"]].to_numpy(), 21)
    Coefs_1, T_Stats_1 = Ols_Hac(Usable["rv30_fwd"], np.column_stack([Usable["iv30"], Stress_Flag]), 21)
    Windows = len(Usable) // 21
    print(f"   RV30 = {Coefs_0[0]:.3f} + {Coefs_0[1]:.2f} IV30            (NW t on IV30 {T_Stats_0[1]:.1f})")
    print(f"   RV30 = {Coefs_1[0]:.3f} + {Coefs_1[1]:.2f} IV30 {Coefs_1[2]:+.3f} stress  (NW t on stress {T_Stats_1[2]:.1f}, "
          f"n = {len(Usable)}, about {Windows} independent windows)")
''')

Add_Code(r'''
# save for the viewer
Regime_Tables = []
for Root in Roots:
    Table = Regimes[Root][["regime_name"]].copy()
    Table["root"] = Root
    Regime_Tables.append(Table.reset_index())
pd.concat(Regime_Tables).to_parquet(Data_Folder / "regimes.parquet", index=False)

Fig, Axes = plt.subplots(1, 2, figsize=(12, 3.6))
Regime_Colors = [("calm (upward)", Index_Color["SPXW"]), ("stress (inverted)", Palette[7])]
for Number in range(len(Roots)):
    Root = Roots[Number]
    Root_Days = Regimes[Root]
    Dates = pd.to_datetime(Root_Days.index)
    Axes[Number].plot(Dates, Root_Days["iv30"] * 100, color=Muted, lw=1.2, zorder=1)

    # dots per regime
    for Regime_Name, Color in Regime_Colors:
        In_Regime = []
        for Name in Root_Days["regime_name"]:
            In_Regime.append(Name == Regime_Name)
        In_Regime = np.array(In_Regime)
        Axes[Number].scatter(Dates[In_Regime], Root_Days.loc[In_Regime, "iv30"] * 100, s=14, color=Color, zorder=2, label=Regime_Name)
    Axes[Number].set_title(f"{Short_Name[Root]} 30-day IV, coloured by surface-shape regime")
    Axes[Number].set_ylabel("IV30 %")
    Axes[Number].legend(fontsize=8)
plt.tight_layout()
Fig.savefig(Figure_Folder / "f4_regimes.png", bbox_inches="tight")
plt.show()
''')

Add_Markdown(r"""
**Result.**
- **Two clusters per index.** On *calm* days long-term IV is above short-term IV. On *stressed* days it's the reverse, and IV
  is higher. Stressed days line up with the sell-offs in Viz 2 and Viz 6.
- **The cluster doesn't help.** Once 30-day IV is in the regression, the stressed-day term is not significant.
- **Caveat:** there are only about 7 independent 30-day windows.
""")

# ---------------- F5
Add_Markdown(r"""
## F5. One surface per day: SSVI vs. SVI

SVI fits each expiry on its own, so neighbouring expiries can disagree and create **impossible prices** (prices that would
allow a risk-free profit). **SSVI** fits a whole day at once with just 3 numbers (plus each expiry's IV at today's price) and is
designed to avoid them.

We check how close SSVI stays to the SVI curves, how well it predicts an expiry we leave out (against a straight-line blend of
the neighbouring SVI curves), and whether any impossible prices remain. We compare with the SVI curves, not raw prices, because
the price tables aren't in the repo.
""")

Add_Code(r'''
Points_Per_Smile = 15


def W_Ssvi(K, Theta, Rho, Eta, Gamma):
    """SSVI total variance at one log-moneyness k, given the ATM total variance Theta."""
    Phi = Eta / (Theta ** Gamma * (1 + Theta) ** (1 - Gamma))
    Inside = Phi * K + Rho
    return Theta / 2 * (1 + Rho * Phi * K + np.sqrt(Inside * Inside + 1 - Rho ** 2))


def Svi_Targets(Day_Fits):
    """Points on each expiry's SVI smile (15 strikes from -3 to +2 standard deviations) to fit SSVI to."""
    K_List = []
    Iv_List = []
    All_Params = Day_Fits[Svi_Columns].to_numpy(float)
    Years = Day_Fits["T"].tolist()
    K_Mins = Day_Fits["k_min"].tolist()
    K_Maxes = Day_Fits["k_max"].tolist()
    for Smile in range(len(Years)):
        Spread = np.sqrt(svi.Svi_Total_Variance(All_Params[Smile], 0.0))
        K_Values = np.linspace(max(K_Mins[Smile], -3 * Spread), min(K_Maxes[Smile], 2 * Spread), Points_Per_Smile)
        K_List.append(K_Values)
        Iv_List.append(svi.Svi_Implied_Vol_List(All_Params[Smile], K_Values, Years[Smile]))
    return K_List, Iv_List


def Ssvi_Residuals(Params, K_Values, Theta_Values, Year_Values, Target_Vols):
    """SSVI vol minus target vol at every point."""
    Rho = float(Params[0])
    Eta = float(Params[1])
    Gamma = float(Params[2])
    Residuals = []
    for Position in range(len(K_Values)):
        W = W_Ssvi(K_Values[Position], Theta_Values[Position], Rho, Eta, Gamma)
        if W < 1e-12:
            W = 1e-12
        Residuals.append(np.sqrt(W / Year_Values[Position]) - Target_Vols[Position])
    return np.array(Residuals)


def Fit_Ssvi(Years, Theta, K_List, Iv_List):
    """Best (rho, eta, gamma) for one day, trying three starting points."""
    # flatten all smiles
    All_K = []
    All_Vols = []
    All_Years = []
    All_Theta = []
    for Smile in range(len(K_List)):
        for Point in range(Points_Per_Smile):
            All_K.append(float(K_List[Smile][Point]))
            All_Vols.append(float(Iv_List[Smile][Point]))
            All_Years.append(float(Years[Smile]))
            All_Theta.append(float(Theta[Smile]))

    Best = None
    for Start in [(-0.7, 1.0, 0.4), (-0.5, 3.0, 0.3), (-0.9, 0.6, 0.6)]:
        Result = least_squares(Ssvi_Residuals, Start, args=(All_K, All_Theta, All_Years, All_Vols),
                               bounds=([-0.999, 1e-3, 0.0], [0.999, 20.0, 1.0]), loss="soft_l1", f_scale=0.01)
        if Best is None or Result.cost < Best.cost:
            Best = Result
    return Best.x


def Atm_Total_Variance_Curve(Day_Fits):
    """Each expiry's ATM total variance, forced to never fall with maturity."""
    Raw = (Day_Fits["atm_iv"] ** 2 * Day_Fits["T"]).to_numpy()
    Curve = []
    Highest = None
    for Value in Raw:
        if Highest is None or Value > Highest:
            Highest = Value
        Curve.append(Highest)
    return np.array(Curve)


def Rmse_Between(Model_Vols, Target_Vols):
    """Root mean squared difference."""
    Squares = []
    for Position in range(len(Target_Vols)):
        Difference = Model_Vols[Position] - Target_Vols[Position]
        Squares.append(Difference * Difference)
    return np.sqrt(np.mean(Squares))


def Ssvi_Vols(K_Values, Theta, Params, Years):
    """SSVI implied vols along one smile."""
    Vols = []
    for K in K_Values:
        Vols.append(np.sqrt(W_Ssvi(K, Theta, Params[0], Params[1], Params[2]) / Years))
    return Vols


def Linear_Interp_Vols(K_Values, Years, Train_Years, Train_Params):
    """Vols from linear interpolation (in maturity) of total variance between the training smiles."""
    Vols = []
    for K in K_Values:
        Variances = []
        for Params in Train_Params:
            Variances.append(svi.Svi_Total_Variance(Params, K, Square_By_Multiplying=True))
        Variance = np.interp(Years, Train_Years, Variances)
        if Variance < 1e-12:
            Variance = 1e-12
        Vols.append(np.sqrt(Variance / Years))
    return Vols


Error_Rows = []
Param_Rows = []
for Root in Roots:
    Long_Enough = Fits[Root]["T"] * 365 >= 2
    Root_Fits = Fits[Root][Long_Enough].sort_values(["date", "T"])
    for Trade_Date, Day_Fits in Root_Fits.groupby("date"):
        Day_Fits = Day_Fits.reset_index(drop=True)
        Years = Day_Fits["T"].to_numpy()
        Theta = Atm_Total_Variance_Curve(Day_Fits)
        K_List, Iv_List = Svi_Targets(Day_Fits)

        # fit on all expiries
        Params = Fit_Ssvi(Years, Theta, K_List, Iv_List)
        Param_Rows.append({"root": Root, "date": Trade_Date, "rho": Params[0], "eta": Params[1], "gamma": Params[2]})
        for J in range(len(Day_Fits)):
            Model_Vols = Ssvi_Vols(K_List[J], Theta[J], Params, Years[J])
            Error_Rows.append({"root": Root, "T": Years[J], "kind": "in-sample", "SSVI": Rmse_Between(Model_Vols, Iv_List[J])})

        # hold out every third expiry (not the first or last)
        Train = []
        Test = []
        for J in range(len(Day_Fits)):
            if J >= 1 and J <= len(Day_Fits) - 2 and (J - 1) % 3 == 0:
                Test.append(J)
            else:
                Train.append(J)
        Train_Years = []
        Train_Theta = []
        Train_K = []
        Train_Iv = []
        for J in Train:
            Train_Years.append(Years[J])
            Train_Theta.append(Theta[J])
            Train_K.append(K_List[J])
            Train_Iv.append(Iv_List[J])
        Train_Years = np.array(Train_Years)
        Train_Theta = np.array(Train_Theta)
        Holdout_Params = Fit_Ssvi(Train_Years, Train_Theta, Train_K, Train_Iv)
        Train_Svi = Day_Fits.iloc[Train][Svi_Columns].to_numpy(float)

        # predict held-out smiles
        for J in Test:
            Theta_J = np.interp(Years[J], Train_Years, Train_Theta)
            Ssvi_Prediction = Ssvi_Vols(K_List[J], Theta_J, Holdout_Params, Years[J])
            Linear_Prediction = Linear_Interp_Vols(K_List[J], Years[J], Train_Years, Train_Svi)
            Error_Rows.append({"root": Root, "T": Years[J], "kind": "held-out expiry",
                               "SSVI": Rmse_Between(Ssvi_Prediction, Iv_List[J]),
                               "linear interp. of SVI": Rmse_Between(Linear_Prediction, Iv_List[J])})

Errors = pd.DataFrame(Error_Rows)
Ssvi_Params = pd.DataFrame(Param_Rows)
Errors["index"] = Errors["root"].map(Short_Name)
Errors["tenor"] = pd.cut(Errors["T"] * 365, [0, 7.5, 30.5, 90.5, 400], labels=["2-7d", "8-30d", "31-90d", "91d+"])
Median_Errors = Errors.groupby(["kind", "index", "tenor"], observed=True)[["SSVI", "linear interp. of SVI"]].median().mul(100)

# longer column names
New_Names = {}
for Column in Median_Errors.columns:
    New_Names[Column] = Column + " (median RMSE, vol pts)"
display(Median_Errors.round(2).rename(columns=New_Names))
print(Ssvi_Params.groupby("root")[["rho", "eta", "gamma"]].median().round(3))
''')

Add_Code(r'''
# Numerical arbitrage check of each day's SSVI surface; and calendar violations of per-expiry SVI on the same strike range
K_Grid = np.linspace(-0.6, 0.3, 400)
Theta_Grid = np.linspace(1e-4, 0.08, 60)


def Ssvi_Grid(Rho, Eta, Gamma):
    """Total variance on the theta x k grid."""
    Grid = []
    for Theta in Theta_Grid:
        Row = []
        for K in K_Grid:
            Row.append(W_Ssvi(K, Theta, Rho, Eta, Gamma))
        Grid.append(Row)
    return Grid


def Has_Calendar_Arbitrage(Grid):
    """True if total variance ever falls as theta (maturity) rises."""
    for Row in range(1, len(Grid)):
        for Col in range(len(K_Grid)):
            if Grid[Row][Col] - Grid[Row - 1][Col] < -1e-12:
                return True
    return False


def Has_Butterfly_Arbitrage(Grid):
    """True if the Durrleman function is negative anywhere (checked on every 6th theta, numerical slopes)."""
    Bad = False
    for Row in range(0, len(Theta_Grid), 6):
        W = np.array(Grid[Row])
        Slope = np.gradient(W, K_Grid)
        Curvature = np.gradient(Slope, K_Grid)
        # skip the grid ends
        for Point in range(2, len(K_Grid) - 2):
            First = 1 - K_Grid[Point] * Slope[Point] / (2 * W[Point])
            G = First * First - Slope[Point] * Slope[Point] / 4 * (1 / W[Point] + 0.25) + Curvature[Point] / 2
            if G < -1e-6:
                Bad = True
    return Bad


# SSVI checks per day
Calendar_Bad = []
Butterfly_Bad = []
for Rho, Eta, Gamma in zip(Ssvi_Params["rho"], Ssvi_Params["eta"], Ssvi_Params["gamma"]):
    Grid = Ssvi_Grid(Rho, Eta, Gamma)
    Calendar_Bad.append(Has_Calendar_Arbitrage(Grid))
    Butterfly_Bad.append(Has_Butterfly_Arbitrage(Grid))

# per-expiry SVI calendar check
Svi_Calendar_Bad = []
for Root in Roots:
    Long_Enough = Fits[Root]["T"] * 365 >= 2
    Root_Fits = Fits[Root][Long_Enough].sort_values(["date", "T"])
    for Trade_Date, Day_Fits in Root_Fits.groupby("date"):
        All_Params = Day_Fits[Svi_Columns].to_numpy(float)
        K_Mins = Day_Fits["k_min"].tolist()
        K_Maxes = Day_Fits["k_max"].tolist()
        for J in range(len(Day_Fits) - 1):
            Spread = np.sqrt(svi.Svi_Total_Variance(All_Params[J], 0.0))
            Low = max(K_Mins[J], K_Mins[J + 1], -3 * Spread)
            High = min(K_Maxes[J], K_Maxes[J + 1], 2 * Spread)
            Falls = False
            for K in np.linspace(Low, High, 50):
                Longer = svi.Svi_Total_Variance(All_Params[J + 1], K, Square_By_Multiplying=True)
                Shorter = svi.Svi_Total_Variance(All_Params[J], K, Square_By_Multiplying=True)
                if Longer < Shorter - 1e-9:
                    Falls = True
            Svi_Calendar_Bad.append(Falls)
print(f"SSVI: days with calendar arbitrage {np.mean(Calendar_Bad):.1%}, with butterfly arbitrage {np.mean(Butterfly_Bad):.1%} (of {len(Ssvi_Params)} day-surfaces)")
print(f"per-expiry SVI: adjacent expiry pairs with calendar arbitrage on the same -3..+2 sd range: {np.mean(Svi_Calendar_Bad):.1%}")

Fig, Axes = plt.subplots(1, 2, figsize=(11, 3.4))
Index_Names = ["SPX", "NDX"]
for Number in range(len(Index_Names)):
    Name = Index_Names[Number]
    Held = Median_Errors.loc["held-out expiry"].loc[Name]
    Inside = Median_Errors.loc["in-sample"].loc[Name]
    X_Values = np.arange(len(Held))

    # three bars per tenor
    Left = []
    Right = []
    for X in X_Values:
        Left.append(X - 0.27)
        Right.append(X + 0.27)
    if Name == "SPX":
        Color = Index_Color["SPXW"]
    else:
        Color = Index_Color["NDXP"]
    Axes[Number].bar(Left, Inside["SSVI"], 0.26, color=Palette[2], label="SSVI, in-sample")
    Axes[Number].bar(X_Values, Held["SSVI"], 0.26, color=Color, label="SSVI, held-out expiry")
    Axes[Number].bar(Right, Held["linear interp. of SVI"], 0.26, color="#b9b8b3", label="linear interp., held-out")
    Axes[Number].set_xticks(X_Values, Held.index)
    Axes[Number].set_title(f"{Name}: distance to the SVI smile")
    Axes[Number].set_ylabel("median RMSE (vol pts)")
Axes[0].legend(fontsize=8)
plt.tight_layout()
Fig.savefig(Figure_Folder / "f5_ssvi.png", bbox_inches="tight")
plt.show()
''')

Add_Markdown(r"""
**Result.**
- **SSVI removes the impossible prices.** None in 340 days, against about 10% of neighbouring expiry pairs for separate SVI
  fits. It stays within about 0.4–0.7 points of SVI.
- **It is worse at filling in a missing expiry.** The straight-line blend is closer (0.15–0.8 vs. 0.5–1.0 points).
- So: use SVI for accuracy, and SSVI when the surface must have no impossible prices.
""")

Add_Markdown(r"""
## Summary

| | Finding |
|---|---|
| F1 | No model predicts **how much** IV is too high (every R² is below 0). Ranking the expiry dates only looks good until we correct for the catch. |
| F2 | **1–3-day options are fairly priced.** SPX options with 16–61 days left are about **13–14% overpriced**. NDX shows no clear overpricing. |
| F3 | About 95% of daily surface changes are the **whole surface moving up or down**. |
| F4 | Days split into **calm** and **stressed** clusters, but the cluster doesn't help predict next month's volatility. |
| F5 | **SSVI** removes impossible prices but is about 0.5 points less accurate than SVI. |

**Not done:** volatility from 5-minute futures prices (we don't have that data).
""")

# write the notebook file
Notebook = nbf.v4.new_notebook(cells=Cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(Notebook, Repo_Folder / "notebooks" / "final_analyses.ipynb")
print("wrote notebooks/final_analyses.ipynb")
