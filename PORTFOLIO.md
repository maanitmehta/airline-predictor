# Portfolio Write-Up: Airline Load Factor & Revenue Yield Prediction

## Problem

Airline load factor (% of seats filled) and RASM (revenue per available seat mile) are the two KPIs that determine whether a carrier is profitable. Both are driven by a mix of macro demand signals (GDP, unemployment, consumer confidence), supply-side inputs (jet fuel cost), and seasonal patterns — but the exact relationship is non-linear and varies by carrier. The goal: build a quarterly prediction system that explains and forecasts these KPIs using publicly available data only.

## Data

Three sources, zero cost:

- **BTS Form 41** (datahub.transportation.gov) — quarterly revenues, RPMs, and ASMs for 8 US carriers from 2000 Q1 to 2024 Q4. Load factor and RASM are derived as RPMs/ASMs and Revenue/ASMs respectively, then cross-validated against published carrier figures.
- **BTS T-100** (data.bts.gov) — annual domestic load factor and passenger totals per carrier, used to compute market share and the Herfindahl-Hirschman Index (HHI) as a competitive-intensity feature.
- **FRED** (api.stlouisfed.org) — six quarterly macro series: real GDP growth, CPI, WTI crude, unemployment, U-Michigan consumer confidence, and US Gulf jet fuel price.

Final panel: 800 rows × 44 columns across 8 carriers and 25 years.

## Approach

**Feature engineering** focused on three ideas:
1. *Delayed demand response* — consumers and corporates don't cut travel the quarter a recession starts; 1Q, 2Q, and 4Q lags on all macro series capture this.
2. *Momentum* — trailing 4Q and 8Q rolling means of load factor and RASM per carrier encode recent performance trends (computed with a 1-period shift to prevent data leakage).
3. *Structural break handling* — 2020-Q2/Q3 are flagged as COVID outliers; the test-set evaluation reports both full and COVID-excluded R² to give an honest picture of model skill.

**Train/test split** is strictly time-based: 2000–2019 for training, 2020–2024 for testing. This prevents lookahead bias and stress-tests the model on the most volatile period in modern aviation history.

Three models were trained per target — OLS (baseline), Random Forest, XGBoost — using 5-fold TimeSeriesSplit cross-validation for hyperparameter validation.

## Results

**RASM** is well-explained by a linear model: OLS achieves R² = 0.77 on the full test set (0.82 excluding COVID). Jet fuel price and trailing RASM trend are the dominant SHAP features. This confirms that revenue yield is largely a pass-through of fuel costs with a macro demand overlay.

**Load factor** is harder: the best model (Random Forest) achieves R² = 0.10 on the full test set, rising to 0.29 when COVID quarters are excluded. The COVID quarters are genuinely unpredictable from pre-2020 data — load factors hit 15–20% versus a normal 80–85%. Outside that structural break, seasonal patterns (Q3 peak), unemployment, and trailing load factor trend explain roughly 30% of variance.

## Business Relevance

- A RASM forecast with R² > 0.77 is actionable for pre-hedging jet fuel exposure and scenario-planning revenue against macro outlooks.
- The load factor model's SHAP decomposition shows that Q3 seasonality, unemployment, and oil price are the dominant controllable signals — useful for capacity planning 1–2 quarters ahead.
- The forward-forecast panel lets an analyst input bespoke macro assumptions (e.g., "recession with $120 oil") and immediately read out expected KPIs per carrier, replacing what would otherwise be a manual spreadsheet exercise.

## Stack

Python 3.9 · pandas · scikit-learn · XGBoost · SHAP · Plotly Dash · BTS + FRED APIs · pytest
