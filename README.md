# AIRPRED — Airline Load Factor & Revenue Yield Predictor

> **Live demo → [airline-predictor.onrender.com](https://airline-predictor.onrender.com)**

Predicts quarterly **load factor** (% of seats filled) and **RASM** (revenue per available seat mile) for 8 major US carriers using macroeconomic and operational variables. End-to-end ML project: public API data acquisition → feature engineering → model training → deployed interactive dashboard.

---

## Dashboard

| Panel | What it shows |
|-------|--------------|
| **KPI cards** | Latest load factor, RASM, and YoY deltas for the selected carrier set |
| **Actual vs Predicted** | Time series with train/test boundary and COVID shading — toggle OLS / RF / XGBoost / Best |
| **Feature Importance** | Top-15 SHAP values for XGBoost (switch between load factor and RASM) |
| **Model Comparison** | MAE / RMSE / R² and COVID-excluded R² side by side across all three models |
| **Forward Forecast** | Set GDP growth, oil price, unemployment, consumer confidence → next-quarter gauge output |
| **Predictions Table** | Filterable, sortable table with one-click CSV export |

---

## Results

| Target | Best Model | Test R² | Non-COVID R² | Test MAE |
|--------|-----------|:-------:|:------------:|:--------:|
| Load Factor | Random Forest | 0.096 | **0.292** | 0.080 |
| RASM | OLS | **0.774** | 0.823 | 0.017 |

**Why the load-factor gap?** The test window (2020–2024) includes COVID quarters where load factors collapsed to 15–20% — a regime no pre-2020 model can predict. Excluding 2020-Q2/Q3 raises R² to 0.29. RASM is near-linear with macro conditions and is well-explained by OLS alone.

**Top SHAP drivers — Load Factor:** trailing load-factor momentum, Q3 seasonality, unemployment, oil price  
**Top SHAP drivers — RASM:** trailing RASM momentum, jet fuel price, oil price, carrier market share

---

## Data Sources

| Source | Series | Frequency | Auth |
|--------|--------|-----------|------|
| [datahub.transportation.gov](https://datahub.transportation.gov) | Form 41 — revenues, ASMs, RPMs | Quarterly | None (Socrata) |
| [data.bts.gov](https://data.bts.gov) | T-100 — load factor, passengers by carrier | Annual | None (Socrata) |
| [FRED](https://fred.stlouisfed.org) | GDP growth, CPI, WTI oil, unemployment, consumer confidence, jet fuel | Quarterly | Free API key |

**Carriers:** AA · DL · UA · WN · AS · B6 · NK · F9  
**Period:** 2000-Q1 → 2024-Q4 · **Panel size:** 800 rows × 44 features

---

## Feature Engineering

| Feature group | Detail |
|--------------|--------|
| **Lagged macro** | 1Q / 2Q / 4Q lags for all 5 FRED series — captures delayed consumer demand response |
| **Seasonality** | Q2 / Q3 / Q4 one-hot dummies (Q1 = reference; Q3 is peak travel) |
| **Market competition** | Carrier market share + industry HHI (Herfindahl index) from T-100 |
| **Rolling trend** | 4Q and 8Q trailing mean + std of load factor and RASM per carrier — shift(1) applied before rolling to prevent leakage |
| **COVID flag** | Binary indicator for 2020-Q2 and 2020-Q3 (structural break) |

---

## Models

| Model | Role |
|-------|------|
| **OLS** | Linear baseline — wins on RASM (R²=0.77) |
| **Random Forest** | Ensemble — wins on load factor (non-COVID R²=0.29); 5-fold TimeSeriesSplit CV |
| **XGBoost** | Gradient boosting — SHAP importance analysis; same CV scheme |

Train/test split is strictly time-based: **2000–2019 train, 2020–2024 test** — no future leakage.

---

## Run Locally

```bash
git clone https://github.com/maanitmehta/airline-predictor.git
cd airline-predictor
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# FRED API key — free at fred.stlouisfed.org/docs/api/api_key.html
echo "FRED_API_KEY=your_key_here" > .env

python3 run_sprint1.py   # fetch raw data from BTS + FRED
python3 run_sprint2.py   # build 44-column feature panel
python3 run_sprint3.py   # train OLS / RF / XGBoost + SHAP
python3 app.py           # dashboard → http://localhost:8052
```

> **macOS without Homebrew:** XGBoost needs `libomp`. If the R framework is installed, patch the dylib directly:
> ```bash
> install_name_tool -change "@rpath/libomp.dylib" \
>   /Library/Frameworks/R.framework/Versions/4.4-arm64/Resources/lib/libomp.dylib \
>   venv/lib/python3.9/site-packages/xgboost/lib/libxgboost.dylib
> ```

---

## Project Structure

```
airline-predictor/
├── config.py                  # carriers, BTS IDs, FRED series, model hyperparams
├── app.py                     # Dash app (port 8052)
├── Procfile                   # gunicorn entry point for Render
├── render.yaml                # Render deployment config
│
├── data/
│   ├── bts_financial.py       # Form 41 quarterly financials (Socrata)
│   ├── bts_t100.py            # T-100 annual load factor (Socrata)
│   ├── fred_macro.py          # FRED macro series (API + World Bank fallback)
│   └── validate.py            # data quality checks
│
├── features/
│   └── build.py               # full feature engineering pipeline
│
├── models/
│   ├── train.py               # training, CV, SHAP, serialisation
│   ├── eval_metrics.json      # test-set MAE / RMSE / R² (all models)
│   └── shap_values.parquet    # SHAP importance table
│
├── dashboard/
│   ├── data.py                # prediction generation + forward forecast
│   └── charts.py              # Plotly figure builders
│
├── assets/
│   └── styles.css             # dark-theme overrides, KPI cards, button group
│
├── tests/                     # 40 pytest tests (~1.5s)
│   ├── test_features.py       # lag offsets, HHI bounds, leakage checks
│   ├── test_models.py         # prediction shapes, metric bounds, SHAP
│   └── test_pipeline.py       # idempotency, dtype stability, row counts
│
└── notebooks/
    └── eda.ipynb              # EDA, feature distributions, model walkthrough
```

---

## Tests

```bash
python3 -m pytest tests/ -v   # 40 tests, ~1.5s
```

Covers: merge correctness, lag offset accuracy, no-leakage rolling features, HHI bounds, model shape / NaN / range checks, pipeline idempotency.

---

## Stack

Python 3.11 · pandas · scikit-learn · XGBoost · SHAP · Plotly Dash · Dash Bootstrap Components · BTS Socrata API · FRED API · pytest · Render
