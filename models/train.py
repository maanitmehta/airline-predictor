"""Sprint 3 — AIRPRED-17 through AIRPRED-23: train, evaluate, and serialise models."""

import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config import (
    FEATURES_DIR, MODELS_DIR, TRAIN_END_YEAR,
    RF_PARAMS, XGB_PARAMS, CV_SPLITS,
)

PANEL      = FEATURES_DIR / "features_panel.parquet"
METRICS_F  = MODELS_DIR / "eval_metrics.json"
SHAP_F     = MODELS_DIR / "shap_values.parquet"

# ── AIRPRED-17: Feature sets (no contemporaneous leakage) ─────────────────────

# Columns that are raw BTS accounting data — excluded from features to avoid leakage
_EXCLUDE = {"carrier", "period", "year", "quarter",
            "asms", "rpms", "op_revenues", "prasm",
            "load_factor", "rasm"}

_CARRIER_CODES = ["AA", "AS", "B6", "DL", "F9", "NK", "UA", "WN"]


def _feature_cols(target: str, panel: pd.DataFrame) -> list[str]:
    """Return feature columns for a given target, excluding the other target."""
    drop = _EXCLUDE | {target}
    return [c for c in panel.columns if c not in drop]


# ── AIRPRED-17: Train / test split ────────────────────────────────────────────

def split(panel: pd.DataFrame, target: str) -> tuple:
    """Time-based split: train ≤ TRAIN_END_YEAR, test > TRAIN_END_YEAR."""
    feat_cols = _feature_cols(target, panel)

    # One-hot encode carrier
    dummies = pd.get_dummies(panel["carrier"], prefix="carrier", drop_first=False)
    X = pd.concat([panel[feat_cols], dummies], axis=1)
    y = panel[target]

    train_mask = panel["year"] <= TRAIN_END_YEAR
    test_mask  = panel["year"] >  TRAIN_END_YEAR

    X_train, y_train = X[train_mask], y[train_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    return X_train, X_test, y_train, y_test, feat_cols + list(dummies.columns)


# ── AIRPRED-18: OLS baseline ──────────────────────────────────────────────────

def train_ols(X_train, y_train) -> Pipeline:
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("model",  LinearRegression()),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# ── AIRPRED-19: Random Forest ─────────────────────────────────────────────────

def train_rf(X_train, y_train) -> Pipeline:
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model",  RandomForestRegressor(**RF_PARAMS)),
    ])
    cv_scores = cross_val_score(pipe, X_train, y_train,
                                cv=tscv, scoring="neg_mean_absolute_error")
    print(f"    RF CV MAE: {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    pipe.fit(X_train, y_train)
    return pipe


# ── AIRPRED-20: XGBoost ───────────────────────────────────────────────────────

def train_xgb(X_train, y_train) -> Pipeline:
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model",  XGBRegressor(**XGB_PARAMS, verbosity=0)),
    ])
    cv_scores = cross_val_score(pipe, X_train, y_train,
                                cv=tscv, scoring="neg_mean_absolute_error")
    print(f"    XGB CV MAE: {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    pipe.fit(X_train, y_train)
    return pipe


# ── AIRPRED-22: Evaluation ────────────────────────────────────────────────────

def evaluate(name: str, pipe, X_test, y_test) -> dict:
    preds = pipe.predict(X_test)
    return {
        "mae":  round(float(mean_absolute_error(y_test, preds)),  6),
        "rmse": round(float(mean_squared_error(y_test, preds) ** 0.5), 6),
        "r2":   round(float(r2_score(y_test, preds)), 4),
    }


def print_metrics(target: str, results: dict) -> None:
    print(f"\n  {'Model':<14} {'MAE':>8} {'RMSE':>8} {'R²':>7}")
    print(f"  {'-'*40}")
    for model, m in results.items():
        if isinstance(m, dict) and "mae" in m:
            print(f"  {model:<14} {m['mae']:>8.4f} {m['rmse']:>8.4f} {m['r2']:>7.4f}")


# ── AIRPRED-21: SHAP feature importance ──────────────────────────────────────

def compute_shap(pipe, X_test, feature_names: list, target: str) -> pd.DataFrame:
    imputed = pipe.named_steps["impute"].transform(X_test)
    X_imp   = pd.DataFrame(imputed, columns=feature_names)
    explainer   = shap.TreeExplainer(pipe.named_steps["model"])
    shap_values = explainer.shap_values(X_imp)
    mean_abs    = np.abs(shap_values).mean(axis=0)
    importance  = pd.DataFrame({
        "feature":    feature_names,
        "shap_importance": mean_abs,
        "target":     target,
    }).sort_values("shap_importance", ascending=False).reset_index(drop=True)
    return importance


# ── AIRPRED-23: Serialise ─────────────────────────────────────────────────────

def save_model(pipe, target: str) -> None:
    path = MODELS_DIR / f"{target}_model.pkl"
    joblib.dump(pipe, path)
    print(f"    Saved → {path}")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(force: bool = False) -> dict:
    if METRICS_F.exists() and not force:
        print(f"[models] Using cached metrics from {METRICS_F}")
        with open(METRICS_F) as f:
            return json.load(f)

    panel = pd.read_parquet(PANEL)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics  = {}
    all_shap     = []

    for target in ["load_factor", "rasm"]:
        print(f"\n{'='*55}")
        print(f"  Target: {target.upper()}")
        print(f"  Train: ≤{TRAIN_END_YEAR}  |  Test: >{TRAIN_END_YEAR}")
        print(f"{'='*55}")

        X_train, X_test, y_train, y_test, feat_names = split(panel, target)
        print(f"  Train rows: {len(X_train)}  |  Test rows: {len(X_test)}")
        print(f"  Features:   {len(feat_names)}")

        results = {}
        trained = {}

        # OLS (AIRPRED-18)
        print("\n  [AIRPRED-18] OLS baseline...")
        ols = train_ols(X_train, y_train)
        results["OLS"] = evaluate("OLS", ols, X_test, y_test)
        trained["OLS"] = ols

        # Random Forest (AIRPRED-19)
        print("\n  [AIRPRED-19] Random Forest...")
        rf = train_rf(X_train, y_train)
        results["RandomForest"] = evaluate("RandomForest", rf, X_test, y_test)
        trained["RandomForest"] = rf

        # XGBoost (AIRPRED-20)
        print("\n  [AIRPRED-20] XGBoost...")
        xgb = train_xgb(X_train, y_train)
        results["XGBoost"] = evaluate("XGBoost", xgb, X_test, y_test)
        trained["XGBoost"] = xgb

        # COVID-excluded metrics for honest held-out assessment
        test_panel   = panel[panel["year"] > TRAIN_END_YEAR]
        non_covid    = test_panel[test_panel["is_covid"] == 0]
        X_nc         = X_test.loc[non_covid.index]
        y_nc         = y_test.loc[non_covid.index]
        results_nc   = {}
        for mname, pipe in trained.items():
            results_nc[mname] = evaluate(mname, pipe, X_nc, y_nc)
        results["_non_covid_rows"] = len(X_nc)
        for mname, m in results_nc.items():
            results[mname]["r2_no_covid"] = m["r2"]

        # Metrics summary (AIRPRED-22)
        print_metrics(target, results)
        print(f"\n  Non-COVID R² (excl. 2020-Q2/Q3):  "
              + "  ".join(f"{k}={v['r2_no_covid']:.4f}" for k, v in results.items()
                          if isinstance(v, dict) and "r2_no_covid" in v))
        all_metrics[target] = results

        # Pick best model by non-COVID R² (fairer measure)
        best_name = max(
            [k for k in results_nc],
            key=lambda k: results_nc[k]["r2"]
        )
        best_pipe = trained[best_name]
        print(f"\n  Best model (non-COVID R²): {best_name}")

        # SHAP on XGBoost regardless (most interpretable tree model) (AIRPRED-21)
        print("\n  [AIRPRED-21] SHAP feature importance (XGBoost)...")
        shap_df = compute_shap(xgb, X_test, feat_names, target)
        all_shap.append(shap_df)
        print("    Top 10 features:")
        for _, row in shap_df.head(10).iterrows():
            print(f"      {row['feature']:<35} {row['shap_importance']:.5f}")

        # Serialise (AIRPRED-23)
        print(f"\n  [AIRPRED-23] Serialising models...")
        save_model(best_pipe, target)          # primary = best by R²
        save_model(ols,       f"{target}_ols")
        save_model(rf,        f"{target}_rf")
        save_model(xgb,       f"{target}_xgb")

    # Persist metrics (AIRPRED-22)
    with open(METRICS_F, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n  Metrics saved → {METRICS_F}")

    # Persist SHAP importance table (AIRPRED-21)
    shap_all = pd.concat(all_shap, ignore_index=True)
    shap_all.to_parquet(SHAP_F, index=False)
    print(f"  SHAP values saved → {SHAP_F}")

    return all_metrics


if __name__ == "__main__":
    run(force=True)
