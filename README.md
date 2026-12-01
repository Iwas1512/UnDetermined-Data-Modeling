# Reading the Market's Volatility Forecast — CS 418, Team UIC Traders

Do option prices overestimate how much the stock market will move? We answer this for options on the S&P 500 (SPXW) and
the Nasdaq-100 (NDXP), using exchange data from 24 Oct 2025 to 30 Jun 2026. For each day we turn option prices into
implied volatility (the move size the market expects) and compare it with how much the index actually moved.

**Final report:** [`reports/final_report.pdf`](reports/final_report.pdf) (source: [`final_report.tex`](reports/final_report.tex))<br>
**Progress report:** [`notebooks/progress_report.ipynb`](notebooks/progress_report.ipynb) ·
PDF: [`progress_report.pdf`](notebooks/progress_report.pdf) (figures only) /
[`progress_report_with_code.pdf`](notebooks/progress_report_with_code.pdf)<br>
**Final analyses:** [`notebooks/final_analyses.ipynb`](notebooks/final_analyses.ipynb) (F1–F5); figures for the slides are in
[`figures/`](figures/)<br>
**Interactive viewer:** [`app/surface_viewer.html`](app/surface_viewer.html). Download it and open it in a browser (Plotly
loads from the internet).

## Layout

| path | what |
|---|---|
| `src/volsurf/data.py` | reads the raw OPRA files into one clean table of options per day |
| `src/volsurf/forwards.py` | the expected index price and interest rate for each expiry, from call and put prices |
| `src/volsurf/black76.py` | the option-pricing formula, and solving it for implied volatility |
| `src/volsurf/svi.py` | fits the SVI curve and the quadratic baseline to each day's prices |
| `scripts/01_prepare_data.py` | raw files → `data/processed/options_*.parquet`, `forwards_*.parquet` |
| `scripts/02_fit_surfaces.py` | fits every smile → `svi_*.parquet` |
| `scripts/03_build_features.py` | daily features and realized volatility → `daily.parquet`, `samples.parquet` |
| `scripts/04_build_viewer.py` | builds `app/surface_viewer.html` |
| `notebooks/progress_report.ipynb` | the progress report |
| `notebooks/final_analyses.ipynb` | the final analyses; writes `figures/*.png`, `regimes.parquet`, `premium_by_tenor.parquet` |
| `scripts/build_final_notebook.py` | writes `final_analyses.ipynb` (edit this, not the notebook) |
| `reports/final_report.tex` | the final report; its figures are in `reports/figures/` |

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # or source .venv/bin/activate
pip install -r requirements.txt
set OPRA_DATA_DIR=<folder with the Databento OPRA job folders>   # export on macOS/Linux
python scripts/01_prepare_data.py
python scripts/02_fit_surfaces.py
python scripts/03_build_features.py
python scripts/04_build_viewer.py
jupyter nbconvert --to notebook --execute --inplace notebooks/progress_report.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/final_analyses.ipynb
python scripts/04_build_viewer.py                    # again, to add the final-analyses results
cd reports && pdflatex final_report.tex              # or: tectonic final_report.tex
```

Step 1 takes about 6 minutes and step 2 about half an hour (on 16 cores). The committed outputs were made with Python 3.12 and pandas 2.
With pandas 3, re-running `final_analyses.ipynb` saves the date column of `regimes.parquet` as `index`, and the second
`04_build_viewer.py` then stops with `KeyError: 'date'`.

## Data

The processed tables the analysis uses (about 5 MB) are in `data/processed/`, so both notebooks and
`scripts/04_build_viewer.py` run right after cloning. [`data/README.md`](data/README.md) explains each table.

The raw OPRA files and the per-option price tables (`options_*.parquet`) are licensed market data and are **not in the repo**.
Source: Databento `OPRA.PILLAR` (`definition` and `statistics` files for `SPXW.OPT` and `NDXP.OPT`, one file per trading day).
Steps 1–3 above need them.
