"""Writes notebooks/final_analyses.ipynb (the analyses planned in Section 8 of the progress report).

Run:  python scripts/build_final_notebook.py
      jupyter nbconvert --to notebook --execute --inplace notebooks/final_analyses.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Reading the Market's Volatility Forecast: final analyses

CS 418 Project · Team UIC Traders · follows `progress_report.ipynb`

This notebook carries out the plan in Section 8 of the progress report, using only the derived tables committed in
`data/processed/`, so it runs from a fresh clone. Figures are also written to `figures/` for the slides.

| Plan item | Section here | Status |
|---|---|---|
| Redesign ML 2/3: predict the **size** of the premium, rank tenors, purged monthly CV, block bootstrap | F1, F2 | done |
| PCA of daily surface changes; cluster **whole daily surfaces**; does the regime predict next-month realized vol? | F3, F4 | done |
| Joint surface across expiries (**SSVI**), calendar-arbitrage-free, compared with per-expiry SVI | F5 | done (against the SVI smiles; see caveat) |
| 5-minute realized vol from E-mini futures | — | **not done**: needs intraday futures data we do not have |
| Interactive page v2 | `app/surface_viewer.html` | premium heatmap and clusters added |
""")

code(r"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats, special
from scipy.optimize import least_squares

ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT_DIR / "src"))
from volsurf import svi

warnings.filterwarnings("ignore")
DATA = ROOT_DIR / "data" / "processed"
FIG = ROOT_DIR / "figures"; FIG.mkdir(exist_ok=True)
ROOTS = ["SPXW", "NDXP"]
NAME = {"SPXW": "SPX", "NDXP": "NDX"}
COLOR = {"SPXW": "#2a78d6", "NDXP": "#eb6834"}
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED = "#0b0b0b", "#6b6a66"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9b8b3", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.8,
    "lines.linewidth": 2.0, "axes.axisbelow": True, "legend.frameon": False, "date.converter": "concise", "figure.facecolor": "white", "axes.facecolor": "white",
})
pd.set_option("display.width", 140, "display.max_columns", 20, "display.precision", 4)
fits = {r: pd.read_parquet(DATA / f"svi_{r}.parquet") for r in ROOTS}
daily = pd.read_parquet(DATA / "daily.parquet")
samples = pd.read_parquet(DATA / "samples.parquet")
rng = np.random.default_rng(0)

def newey_west_t(x, lags):
    x = np.asarray(x, float); n = len(x); mu = x.mean(); e = x - mu
    s = e @ e / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)

def ols_hac(y, X, lags):
    # OLS coefficients with Newey-West (Bartlett) standard errors
    X = np.column_stack([np.ones(len(y)), X]); y = np.asarray(y, float)
    XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ y; u = y - X @ b
    Xu = X * u[:, None]; S = Xu.T @ Xu
    for l in range(1, lags + 1):
        G = Xu[l:].T @ Xu[:-l]; S += (1 - l / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return b, b / se
print(f"{len(samples):,} (index, date, expiry) samples; {daily['date'].nunique()} trading days")
""")

# ---------------- F1
md(r"""
## F1. Redesigned prediction task: the *size* of the premium

**Why the change.** ML 2/3 in the progress report predicted a yes/no label ("did implied exceed realized?"). The label
throws away how large the miss was, and its base rate swung from 24% to 99% between months. We now predict the
**log volatility ratio**

$$y = \ln\frac{\sigma_{\text{realized to expiry}}}{\sigma_{\text{ATM implied}}} = \tfrac12 \ln\frac{RV_{\text{total}}}{IV^2 T}$$

so $y<0$ means the option overestimated the move, and $y=-0.10$ means realized vol came in about 10% below implied.

**Models** (same 12 features as ML 2/3, with IV/RV21 in logs):
- baselines: *zero* (implied vol is an unbiased forecast), *training mean*, *linear on tenor + index* (the cross-sectional signal from Viz 5)
- ridge regression, Huber regression (robust to the 1–3-day outliers), random forest

**Evaluation.** Purged leave-one-month-out CV, as in the progress report: for each test month, train only on samples whose
[trade date, expiry] window does not overlap that month. Two scores:
1. **Out-of-sample R²** against the variance of $y$ (negative = worse than predicting the overall mean).
2. **Cross-sectional rank correlation:** on each (index, date), Spearman between predicted and realized $y$ across expiries,
   averaged over dates. This asks "can the model rank which tenors are most overpriced *today*?". 95% CI from a bootstrap over
   trade dates (expiries priced on one date share one future path).
""")

code(r"""
s = samples[samples["rv_total_var"] > 0].copy()
s["y"] = 0.5 * np.log(s["rv_total_var"] / s["iv_total_var"])
s["log_days"] = np.log(s["days"])
s["log_iv_rv21"] = np.log(s["atm_iv"] / s["rv21"])
s["rv5_over_rv21"] = s["rv5"] / s["rv21"]
s["term_slope"] = s["iv30"] - s["iv7"]
s["skew_norm"] = s["atm_skew"] * np.sqrt(s["T"])
s["is_ndx"] = (s["root"] == "NDXP").astype(int)
FEATURES = ["log_days", "atm_iv", "log_iv_rv21", "rv5_over_rv21", "ret5", "ret21", "drawdown21",
            "term_slope", "skew30", "skew_norm", "pc_oi", "is_ndx"]
s = s.dropna(subset=FEATURES + ["y"]).reset_index(drop=True)
s["month"] = pd.to_datetime(s["date"]).dt.to_period("M")
s["n_days"] = [np.busday_count(a, b) for a, b in zip(s["date"], s["expiry"])]
print(f"{len(s):,} samples; y mean {s['y'].mean():+.3f}, median {s['y'].median():+.3f}, sd {s['y'].std():.3f}")
""")

code(r"""
from sklearn.linear_model import LinearRegression, Ridge, HuberRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

MODELS = {
    "Baseline: zero (IV unbiased)": None,
    "Baseline: training mean": "mean",
    "Baseline: tenor + index (linear)": (lambda: LinearRegression(), ["log_days", "is_ndx"]),
    "Ridge, all features": (lambda: make_pipeline(StandardScaler(), Ridge(alpha=10)), FEATURES),
    "Huber, all features": (lambda: make_pipeline(StandardScaler(), HuberRegressor(alpha=1, max_iter=2000)), FEATURES),
    "Random forest, all features": (lambda: RandomForestRegressor(300, min_samples_leaf=50, max_features=0.5,
                                                                  random_state=0, n_jobs=1), FEATURES),
}
PRED = {k: np.full(len(s), np.nan) for k in MODELS}
for m in sorted(s["month"].unique()):
    te = (s["month"] == m).to_numpy()
    tr = ~te & ((s["expiry"] < m.start_time.date()) | (s["date"] > m.end_time.date())).to_numpy()
    ytr = s.loc[tr, "y"]
    for k, spec in MODELS.items():
        if spec is None:
            PRED[k][te] = 0.0
        elif spec == "mean":
            PRED[k][te] = ytr.mean()
        else:
            make, cols = spec
            PRED[k][te] = make().fit(s.loc[tr, cols], ytr).predict(s.loc[te, cols])

def xsec_rho(pred):
    g = s.assign(p=pred).groupby(["root", "date"])
    r = g.apply(lambda d: stats.spearmanr(d["p"], d["y"])[0] if d["p"].nunique() > 1 and len(d) >= 5 else np.nan).dropna()
    if r.empty:
        return np.nan, (np.nan, np.nan)
    boots = [r.to_numpy()[rng.integers(0, len(r), len(r))].mean() for _ in range(500)]
    return r.mean(), tuple(np.percentile(boots, [2.5, 97.5]))

y = s["y"].to_numpy(); sst = np.sum((y - y.mean()) ** 2)
rows = []
for k, p in PRED.items():
    e = p - y; rho, ci = xsec_rho(p)
    rows.append({"model": k, "MAE": np.mean(np.abs(e)), "out-of-sample R2": 1 - np.sum(e ** 2) / sst,
                 "cross-sec. rank corr.": rho, "95% CI": "" if np.isnan(rho) else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"})
f1 = pd.DataFrame(rows).set_index("model")
f1.round(3)
""")

code(r"""
# Per-month view: R2 within each test month, relative to that month's own mean (how well the model ranks within the month)
pm = []
for m in sorted(s["month"].unique()):
    te = (s["month"] == m).to_numpy(); yt = y[te]
    pm.append({"month": str(m), "n": int(te.sum()), "mean y": yt.mean(),
               **{k.split(",")[0].replace("Baseline: ", ""): 1 - np.sum((PRED[k][te] - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
                  for k in ["Baseline: training mean", "Baseline: tenor + index (linear)", "Ridge, all features", "Random forest, all features"]}})
pd.DataFrame(pm).set_index("month").round(3)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
order = list(f1.index)
cols = [MUTED, MUTED, CAT[2], COLOR["SPXW"], COLOR["SPXW"], CAT[6]]
ax[0].barh(order[::-1], f1["out-of-sample R2"][::-1], color=cols[::-1], height=0.6)
ax[0].axvline(0, color=INK, lw=0.8); ax[0].set_title("Out-of-sample R² (purged leave-one-month-out)")
ax[0].set_xlabel("R² (below 0 = worse than the overall mean)")
ok = f1["cross-sec. rank corr."].notna()
r = f1[ok]; lo = r["95% CI"].str.extract(r"\[([^,]+),").astype(float)[0]; hi = r["95% CI"].str.extract(r", ([^\]]+)\]").astype(float)[0]
ax[1].barh(r.index[::-1], r["cross-sec. rank corr."][::-1], xerr=[(r["cross-sec. rank corr."] - lo)[::-1], (hi - r["cross-sec. rank corr."])[::-1]],
           color=[c for c, o in zip(cols, ok) if o][::-1], height=0.6)
ax[1].axvline(0, color=INK, lw=0.8); ax[1].set_title("Ranking tenors on each date (Spearman, 95% CI)")
ax[1].set_xlabel("rank correlation, predicted vs realized log(RV/IV)")
plt.tight_layout(); fig.savefig(FIG / "f1_premium_regression.png", bbox_inches="tight"); plt.show()
""")

md(r"""
**Result.**
- **No model predicts the size of the premium out of sample.** Every model has negative out-of-sample R². The models that use
  market-state features (ridge, Huber, forest) do *worse* than the simple tenor + index line. This confirms, with a better-posed
  target, the negative result of ML 2/3: *when* options are overpriced is not predictable from these features over 8 months.
- **The ranking across tenors is predictable.** On a given day, the tenor-only model's predicted ordering of expiries agrees with the realized
  ordering (rank correlation about +0.17, 95% CI clear of zero). Adding market-state features does not improve it.
- So the stable, usable information is **cross-sectional** (which expiries are richest), not **temporal** (which days are richest).
  F2 measures that cross-section properly, against the fair-pricing null.
""")

# ---------------- F2
md(r"""
## F2. The premium by tenor, net of the fair-pricing effect (H3, as a size)

Viz 5 showed that a fair forecast "overestimates" more than half the time. The same skew biases the **log ratio**: if implied vol is
exactly right and returns are normal, realized variance over *n* days is $\sigma^2\chi^2_n/n$, so

$$E[y \mid \text{fair}] = \tfrac12\,E\!\left[\ln \tfrac{\chi^2_n}{n}\right] = \tfrac12\left[\psi(n/2) + \ln(2/n)\right]$$

which is −0.64 for a 1-day option and about −0.02 at one month. We subtract it and call the rest the **excess premium**.
Error bars: 95% bootstrap over trade dates.
""")

code(r"""
s["null_y"] = 0.5 * (special.digamma(s["n_days"] / 2) + np.log(2 / s["n_days"]))
s["excess"] = s["y"] - s["null_y"]
s["tenor"] = pd.cut(s["days"], [0, 3.5, 8.5, 15.5, 31.5, 61.5, 400], labels=["1-3d", "4-8d", "9-15d", "16-31d", "32-61d", "62d+"])

def date_ci(g, col, B=500):
    by = g.groupby("date")[col].agg(["sum", "size"])
    idx = rng.integers(0, len(by), size=(B, len(by)))
    return np.percentile(by["sum"].to_numpy()[idx].sum(1) / by["size"].to_numpy()[idx].sum(1), [2.5, 97.5])

rows = []
for r in ROOTS:
    for t, g in s[s.root == r].groupby("tenor", observed=True):
        lo, hi = date_ci(g, "excess")
        rows.append({"index": NAME[r], "tenor": t, "samples": len(g), "raw log(RV/IV)": g["y"].mean(),
                     "fair-pricing value": g["null_y"].mean(), "excess premium": g["excess"].mean(), "CI low": lo, "CI high": hi,
                     "implied above fair by (%)": (np.exp(-g["excess"].mean()) - 1) * 100})
f2 = pd.DataFrame(rows).set_index(["index", "tenor"])
f2.reset_index().assign(tenor=lambda d: d["tenor"].astype(str)).to_parquet(DATA / "premium_by_tenor.parquet", index=False)   # for the viewer
display(f2.round(3))

fig, ax = plt.subplots(figsize=(8.5, 3.8))
for i, r in enumerate(["SPX", "NDX"]):
    d = f2.loc[r]; x = np.arange(len(d)) + (i - 0.5) * 0.22
    ax.errorbar(x, -d["excess premium"] * 100, yerr=[(d["CI high"] - d["excess premium"]) * 100, (d["excess premium"] - d["CI low"]) * 100],
                fmt="o", ms=7, color=COLOR["SPXW" if r == "SPX" else "NDXP"], lw=1.5, capsize=0, label=r)
ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(range(len(d)), d.index)
ax.set_ylabel("implied vol above fair (≈ %)"); ax.set_xlabel("days to expiry")
ax.set_title("Excess volatility premium by tenor, after removing the fair-pricing effect"); ax.legend()
plt.tight_layout(); fig.savefig(FIG / "f2_excess_premium.png", bbox_inches="tight"); plt.show()
""")

md(r"""
**Result.**
- **1–3-day options are fairly priced:** once the fair-pricing effect is removed, their excess premium is about zero (the CI covers zero).
- **From 4 days out there is a real premium.** For SPX, implied vol is about 11% above fair at 4–15 days, peaks at about 13–15% for
  2 weeks to 2 months, and is about 10% beyond 2 months. Every CI from 4 days on excludes zero. NDX has the same pattern at about half
  the size (about 7%, falling to 3% beyond 2 months).
- This settles the tenor question that Viz 4 (raw gaps) left open. The raw log gap is *largest* for the shortest options only because
  of the fair-pricing effect. Net of it, short options are fair and the premium sits in **2-week to 2-month SPX options**.
- Caveat: one 8-month period; long tenors contain only a few independent outcomes.
""")

# ---------------- F3
md(r"""
## F3. What moves the surface? PCA of daily changes

Each day's SVI surface is sampled on a fixed grid: 5 tenors (7, 14, 30, 60, 90 days) × 5 strikes at fixed standardized
moneyness $x = \ln(K/F)/(0.15\sqrt{T}) \in \{-1.5, -1, -0.5, 0, +0.5\}$ (a fixed 15% scale, so the grid does not move with the vol level).
That gives 25 implied vols per day. We run PCA on the **day-to-day changes** of these 25 numbers, separately for SPX and NDX.
""")

code(r"""
TEN = np.array([7, 14, 30, 60, 90]) / 365
XS = np.array([-1.5, -1.0, -0.5, 0.0, 0.5])
def surface_vec(g):
    g = g.sort_values("T"); Ts = g["T"].to_numpy(); P = g[["a", "b", "rho", "m", "s"]].to_numpy(float)
    if TEN[0] < Ts[0] or TEN[-1] > Ts[-1]:
        return None
    out = []
    for T in TEN:
        k = XS * 0.15 * np.sqrt(T)
        W = np.array([svi.w_svi(p, k) for p in P])
        out.append(np.sqrt(np.maximum([np.interp(T, Ts, W[:, j]) for j in range(len(k))], 1e-12) / T))
    return np.concatenate(out)
GRID = {}
for r in ROOTS:
    v = {d: surface_vec(g) for d, g in fits[r].groupby("date")}
    GRID[r] = pd.DataFrame({d: x for d, x in v.items() if x is not None}).T.sort_index()
    print(f"{NAME[r]}: {len(GRID[r])} daily surfaces on the 5x5 grid")

from sklearn.decomposition import PCA
PCS = {}
fig, ax = plt.subplots(2, 3, figsize=(12, 6.2))
for i, r in enumerate(ROOTS):
    pca = PCA(5).fit(GRID[r].diff().dropna() * 100)
    PCS[r] = pca
    print(f"{NAME[r]}: variance explained by PC1-5 = {np.round(pca.explained_variance_ratio_ * 100, 1)} %")
    for j, lab in enumerate(["PC1", "PC2", "PC3"]):
        c = pca.components_[j].reshape(len(TEN), len(XS))
        c = c * np.sign(c[:, 3].sum() if j == 0 else (c[0, 3] - c[-1, 3]) if j == 1 else (c[0, 0] - c[0, -1]))
        a = ax[i, j]
        for t in range(len(TEN)):
            a.plot(XS, c[t], color=plt.cm.Blues(0.35 + 0.65 * t / (len(TEN) - 1)), lw=1.8, label=f"{int(TEN[t]*365)}d")
        a.axhline(0, color=INK, lw=0.6)
        a.set_title(f"{NAME[r]} {lab}: {pca.explained_variance_ratio_[j]:.1%} of variance")
        a.set_xlabel("standardized moneyness"); a.set_xticks(XS)
ax[0, 0].legend(fontsize=7.5, ncol=2)
plt.tight_layout(); fig.savefig(FIG / "f3_pca.png", bbox_inches="tight"); plt.show()
""")

md(r"""
**Result.** Three factors explain about 99% of daily surface moves, for both indexes:
- **PC1, level (~95%):** the whole surface moves up or down together, about 3 times as much at 7 days as at 90 days.
- **PC2, term structure (~3%):** the short end moves against the long end (the inversion seen in Viz 2).
- **PC3, short-dated shape (<1%):** the 7–14-day smile changes on its own (its skew for SPX, its level for NDX).

So a day's change in the volatility surface is almost one number. Combined with F1, this explains why market-state features do so little:
most of the information is a single level that is already in the price.
""")

# ---------------- F4
md(r"""
## F4. Regimes: clustering whole daily surfaces

The progress report's ML 4 clustered single smiles. Here each **day** is one observation: the 25-point surface from F3, divided by
that day's 30-day ATM vol so that only its *shape* (term structure and skew) is clustered. k-means, k chosen by silhouette.
Then we test whether the regime adds anything to the 30-day implied vol as a forecast of the next 30 days' realized vol:

$$RV30_{t\to t+30} = a + b\,IV30_t + c\cdot \mathbb 1[\text{regime}_t = \text{stress}] + e_t$$

with Newey–West standard errors (21 lags), because the 30-day windows overlap.
""")

code(r"""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
REG = {}
for r in ROOTS:
    X = GRID[r].to_numpy(); Xn = X / X[:, 2 * len(XS) + 3][:, None]       # divide by 30d ATM
    sil = {k: silhouette_score(Xn, KMeans(k, n_init=20, random_state=0).fit_predict(Xn)) for k in range(2, 6)}
    k = max(sil, key=sil.get)
    lab = KMeans(k, n_init=20, random_state=0).fit_predict(Xn)
    d = daily[daily.root == r].set_index("date").loc[GRID[r].index].copy()
    d["regime"] = lab
    # name regimes by 7d-vs-90d slope: the regime with the most inverted term structure is "stress"
    slope = pd.Series(Xn[:, 3] - Xn[:, 4 * len(XS) + 3]).groupby(lab).mean()
    names = {c: ("stress (inverted)" if c == slope.idxmax() else "calm (upward)") for c in slope.index}
    d["regime_name"] = d["regime"].map(names)
    REG[r] = d
    print(f"{NAME[r]}: silhouette by k {({kk: round(v, 3) for kk, v in sil.items()})} -> k = {k}")
    display(d.groupby("regime_name")[["iv30", "skew30", "ret21", "rv30_fwd"]].agg(["mean"]).round(3)
             .assign(days=d.groupby("regime_name").size()))
    dd = d.dropna(subset=["rv30_fwd", "iv30"])
    stress = (dd["regime_name"] == "stress (inverted)").astype(float)
    b0, t0 = ols_hac(dd["rv30_fwd"], dd[["iv30"]].to_numpy(), 21)
    b1, t1 = ols_hac(dd["rv30_fwd"], np.column_stack([dd["iv30"], stress]), 21)
    print(f"   RV30 = {b0[0]:.3f} + {b0[1]:.2f} IV30            (NW t on IV30 {t0[1]:.1f})")
    print(f"   RV30 = {b1[0]:.3f} + {b1[1]:.2f} IV30 {b1[2]:+.3f} stress  (NW t on stress {t1[2]:.1f}, n = {len(dd)}, about {len(dd)//21} independent windows)")
""")

code(r"""
pd.concat([REG[r][["regime_name"]].assign(root=r).reset_index() for r in ROOTS]).to_parquet(DATA / "regimes.parquet", index=False)   # for the viewer
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for i, r in enumerate(ROOTS):
    d = REG[r]; t = pd.to_datetime(d.index)
    ax[i].plot(t, d["iv30"] * 100, color=MUTED, lw=1.2, zorder=1)
    for j, (nm, c) in enumerate([("calm (upward)", COLOR["SPXW"]), ("stress (inverted)", CAT[7])]):
        m = d["regime_name"] == nm
        ax[i].scatter(t[m], d.loc[m, "iv30"] * 100, s=14, color=c, zorder=2, label=nm)
    ax[i].set_title(f"{NAME[r]} 30-day IV, coloured by surface-shape regime"); ax[i].set_ylabel("IV30 %"); ax[i].legend(fontsize=8)
plt.tight_layout(); fig.savefig(FIG / "f4_regimes.png", bbox_inches="tight"); plt.show()
""")

md(r"""
**Result.**
- **Two regimes per index.** Silhouette picks *k* = 2: a calm regime with an upward-sloping term structure and a stress regime with an
  inverted one, higher IV and steeper skew, falling after negative returns. They line up with the sell-offs in Viz 2 and Viz 6.
- **The regime does not add forecasting power beyond IV30.** Once IV30 is in the regression, the stress indicator's Newey–West t-statistic
  is small. The shape information is mostly already in the level (consistent with F3).
- Caveat: the clusters are fitted on the whole window (the labels use future days' shapes), and there are only ~7 independent 30-day windows.
""")

# ---------------- F5
md(r"""
## F5. One surface per day: SSVI against per-expiry SVI

Per-expiry SVI fits each smile well (ML 1) but leaves calendar arbitrage in the wings, because each expiry is fitted alone. **SSVI**
(Gatheral–Jacquier 2014) describes the whole day with the ATM total-variance curve $\theta_t$ plus three numbers:

$$w(k,\theta_t)=\tfrac{\theta_t}{2}\Big(1+\rho\varphi(\theta_t)k+\sqrt{(\varphi(\theta_t)k+\rho)^2+1-\rho^2}\Big),\qquad \varphi(\theta)=\frac{\eta}{\theta^{\gamma}(1+\theta)^{1-\gamma}}$$

$\theta_t$ = each expiry's ATM total variance (forced non-decreasing in $T$). We fit $(\rho,\eta,\gamma)$ per day by least squares, with
$\gamma\in[0,1]$, $\eta\in(0,20]$.

**Test.**
- *In-sample:* how far the SSVI surface is from each expiry's SVI smile, on −3 to +2 standard deviations.
- *Held-out expiries:* drop every third expiry, re-fit, and predict the dropped smiles. Baseline = linear interpolation of total
  variance between neighbouring SVI smiles (the method used for the constant-maturity features).
- *Arbitrage:* checked numerically on a dense grid.

**Caveat.** The target is the SVI smile, not the raw quotes (the quote tables are not in the repo). SVI is within ~0.3–1 vol points of
quotes on held-out strikes (ML 1), so errors here are relative to that. Re-running against quotes needs the local quote tables.
""")

code(r"""
NK = 15
def w_ssvi(k, th, rho, eta, gam):
    phi = eta / (th ** gam * (1 + th) ** (1 - gam))
    return th / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))

def svi_targets(g):
    K, IV = [], []
    for p, T, lo, hi in zip(g[["a", "b", "rho", "m", "s"]].to_numpy(float), g["T"], g["k_min"], g["k_max"]):
        sd = np.sqrt(svi.w_svi(p, 0.0))
        k = np.linspace(max(lo, -3 * sd), min(hi, 2 * sd), NK)
        K.append(k); IV.append(svi.iv_svi(p, k, T))
    return K, IV

def fit_ssvi(T, theta, K, IV):
    k, iv = np.concatenate(K), np.concatenate(IV)
    Tt, th = np.repeat(T, NK), np.repeat(theta, NK)
    res = lambda q: np.sqrt(np.maximum(w_ssvi(k, th, *q), 1e-12) / Tt) - iv
    best = None
    for q0 in [(-0.7, 1.0, 0.4), (-0.5, 3.0, 0.3), (-0.9, 0.6, 0.6)]:
        r = least_squares(res, q0, bounds=([-0.999, 1e-3, 0.0], [0.999, 20.0, 1.0]), loss="soft_l1", f_scale=0.01)
        best = r if best is None or r.cost < best.cost else best
    return best.x

rows, params = [], []
for r in ROOTS:
    f = fits[r][fits[r]["T"] * 365 >= 2].sort_values(["date", "T"])
    for d, g in f.groupby("date"):
        g = g.reset_index(drop=True); T = g["T"].to_numpy()
        theta = np.maximum.accumulate((g["atm_iv"] ** 2 * g["T"]).to_numpy())
        K, IV = svi_targets(g)
        q = fit_ssvi(T, theta, K, IV); params.append({"root": r, "date": d, "rho": q[0], "eta": q[1], "gamma": q[2]})
        for j in range(len(g)):
            rows.append({"root": r, "T": T[j], "kind": "in-sample",
                         "SSVI": np.sqrt(np.mean((np.sqrt(w_ssvi(K[j], theta[j], *q) / T[j]) - IV[j]) ** 2))})
        ho = np.zeros(len(g), bool); ho[1:-1][::3] = True; tr = ~ho
        qh = fit_ssvi(T[tr], theta[tr], [K[i] for i in np.where(tr)[0]], [IV[i] for i in np.where(tr)[0]])
        Ptr = g.loc[tr, ["a", "b", "rho", "m", "s"]].to_numpy(float)
        for j in np.where(ho)[0]:
            th_j = np.interp(T[j], T[tr], theta[tr])
            iv_s = np.sqrt(w_ssvi(K[j], th_j, *qh) / T[j])
            Wn = np.array([svi.w_svi(p, K[j]) for p in Ptr])
            iv_l = np.sqrt(np.maximum([np.interp(T[j], T[tr], Wn[:, i]) for i in range(NK)], 1e-12) / T[j])
            rows.append({"root": r, "T": T[j], "kind": "held-out expiry",
                         "SSVI": np.sqrt(np.mean((iv_s - IV[j]) ** 2)), "linear interp. of SVI": np.sqrt(np.mean((iv_l - IV[j]) ** 2))})
ss = pd.DataFrame(rows); prm = pd.DataFrame(params)
ss["index"] = ss["root"].map(NAME)
ss["tenor"] = pd.cut(ss["T"] * 365, [0, 7.5, 30.5, 90.5, 400], labels=["2-7d", "8-30d", "31-90d", "91d+"])
tab = ss.groupby(["kind", "index", "tenor"], observed=True)[["SSVI", "linear interp. of SVI"]].median().mul(100)
display(tab.round(2).rename(columns=lambda c: c + " (median RMSE, vol pts)"))
print(prm.groupby("root")[["rho", "eta", "gamma"]].median().round(3))
""")

code(r"""
# Numerical arbitrage check of each day's SSVI surface; and calendar violations of per-expiry SVI on the same strike range
kg = np.linspace(-0.6, 0.3, 400); ths = np.linspace(1e-4, 0.08, 60)
cal_bad, fly_bad = [], []
for _, p in prm.iterrows():
    W = np.array([w_ssvi(kg, t, p.rho, p.eta, p.gamma) for t in ths])
    cal_bad.append(bool((np.diff(W, axis=0) < -1e-12).any()))
    bad = False
    for t in ths[::6]:
        w = W[list(ths).index(t)]; w1 = np.gradient(w, kg); w2 = np.gradient(w1, kg)
        g = (1 - kg * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2
        bad |= bool((g[2:-2] < -1e-6).any())
    fly_bad.append(bad)
svi_cal = []
for r in ROOTS:
    for d, g in fits[r][fits[r]["T"] * 365 >= 2].sort_values(["date", "T"]).groupby("date"):
        P = g[["a", "b", "rho", "m", "s"]].to_numpy(float)
        for i in range(len(g) - 1):
            sd = np.sqrt(svi.w_svi(P[i], 0.0))
            k = np.linspace(max(g["k_min"].iloc[i], g["k_min"].iloc[i + 1], -3 * sd), min(g["k_max"].iloc[i], g["k_max"].iloc[i + 1], 2 * sd), 50)
            svi_cal.append(bool((svi.w_svi(P[i + 1], k) < svi.w_svi(P[i], k) - 1e-9).any()))
print(f"SSVI: days with calendar arbitrage {np.mean(cal_bad):.1%}, with butterfly arbitrage {np.mean(fly_bad):.1%} (of {len(prm)} day-surfaces)")
print(f"per-expiry SVI: adjacent expiry pairs with calendar arbitrage on the same -3..+2 sd range: {np.mean(svi_cal):.1%}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for i, r in enumerate(["SPX", "NDX"]):
    h = tab.loc["held-out expiry"].loc[r]; ins = tab.loc["in-sample"].loc[r]
    x = np.arange(len(h))
    ax[i].bar(x - 0.27, ins["SSVI"], 0.26, color=CAT[2], label="SSVI, in-sample")
    ax[i].bar(x, h["SSVI"], 0.26, color=COLOR["SPXW" if r == "SPX" else "NDXP"], label="SSVI, held-out expiry")
    ax[i].bar(x + 0.27, h["linear interp. of SVI"], 0.26, color="#b9b8b3", label="linear interp., held-out")
    ax[i].set_xticks(x, h.index); ax[i].set_title(f"{r}: distance to the SVI smile"); ax[i].set_ylabel("median RMSE (vol pts)")
ax[0].legend(fontsize=8)
plt.tight_layout(); fig.savefig(FIG / "f5_ssvi.png", bbox_inches="tight"); plt.show()
""")

md(r"""
**Result.**
- **SSVI summarizes a whole day's surface in 3 numbers (plus the ATM curve)** and stays within about 0.5–0.7 vol points of the
  per-expiry SVI smiles in-sample.
- **It removes the arbitrage:** none of the 340 fitted day-surfaces shows calendar or butterfly arbitrage on the test grid. Per-expiry SVI
  has calendar arbitrage in about 10% of adjacent expiry pairs over the same −3 to +2 standard-deviation range (more in the far wings,
  Section 6 of the progress report).
- **It is not a better interpolator.** For a held-out expiry, linear interpolation between the neighbouring SVI smiles is closer
  (0.15–0.8 vs 0.5–1.0 vol points), because a single ρ per day cannot follow the steeper short-dated skew.
- **Trade-off:** use per-expiry SVI for accuracy and SSVI when an arbitrage-free surface is required (e.g. for pricing or simulation).
  A natural extension is a ρ that varies with maturity (eSSVI).
""")

md(r"""
## Summary of the final analyses

| | Finding |
|---|---|
| F1 | No model predicts the **size** of the premium over time (all out-of-sample R² < 0). The cross-sectional ranking of tenors on a given day is predictable (ρ ≈ +0.17). |
| F2 | After removing the fair-pricing effect, **1–3-day options are fairly priced**. From 4 days out SPX implied vol is about 11–15% above fair (peak at 2 weeks–2 months); NDX about half that. |
| F3 | About 95% of daily surface moves are a **parallel level shift**. Term structure ~3%, skew/curvature <1%. |
| F4 | Daily surfaces fall into a **calm** and a **stress** regime. The regime does **not** improve on IV30 as a forecast of next-month realized vol. |
| F5 | **SSVI** gives an arbitrage-free surface at a cost of about 0.5 vol points. It does not beat linear interpolation of SVI on held-out expiries. |

**Not done:** 5-minute realized vol (needs E-mini futures intraday data).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, ROOT / "notebooks" / "final_analyses.ipynb")
print("wrote notebooks/final_analyses.ipynb")
