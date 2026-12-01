# Data

Processed tables built from Databento OPRA end-of-day data for S&P 500 (SPXW) and Nasdaq-100 (NDXP) options, 24 Oct 2025 –
30 Jun 2026 (170 trading days). Scripts `01`–`03` build the first four. `notebooks/final_analyses.ipynb` builds the last two.

| file | rows | one row per | main columns |
|---|---|---|---|
| `processed/forwards_{SPXW,NDXP}.parquet` | 6,690 / 5,574 | date × expiry | `F` expected index price at expiry, `DF` discount factor, `r_day` interest rate, `method` |
| `processed/svi_{SPXW,NDXP}.parquet` | 6,672 / 5,574 | date × expiry (one fitted smile) | the SVI curve's 5 numbers `a b rho m s`, `atm_iv` (IV at today's price), `atm_skew`, fit errors (`rmse_*`, `cv_rmse_*`), impossible-price check, open interest and volume |
| `processed/daily.parquet` | 340 | date × index | IV at 7–90 days (`iv7…iv90`), `skew30`, index level `S`, returns, recent realized volatility `rv5 rv21`, next-30-day realized volatility `rv30_fwd` |
| `processed/samples.parquet` | 10,135 | index × date × expiry | the machine-learning table: SVI fit + daily features + `rv_to_expiry`, label `overestimate` |
| `processed/regimes.parquet` | 340 | date × index | `regime_name`: `calm (upward)` or `stress (inverted)` (final analyses F4) |
| `processed/premium_by_tenor.parquet` | 12 | index × days-to-expiry group | `excess premium` with `CI low`/`CI high`, `variance ratio` with `VR low`/`VR high` (final analyses F2) |

Volatilities are yearly decimals (0.15 = 15%). `T` is time to expiry in years. `k` = ln(strike / `F`).

**Not in the repo:** the per-option price tables `processed/options_{SPXW,NDXP}.parquet` (4.6 M rows of closing bid/ask,
volume and open interest) and the raw OPRA files. They are licensed exchange data, and the SPX table is over GitHub's 100 MB
limit. Without them the notebooks still run: the cells that need them print a note and skip, and the smile figure shows the
SVI curves without the bid–ask bars.
