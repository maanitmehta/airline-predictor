"""AIRPRED-33: Unit tests — model output correctness."""

import json
import joblib
import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import FEATURES_DIR, MODELS_DIR, TRAIN_END_YEAR
from dashboard.data import load_panel, generate_predictions


@pytest.fixture(scope="module")
def panel():
    p = load_panel()
    p["year"] = p["year"].astype(int)
    return p


@pytest.fixture(scope="module")
def preds(panel):
    return generate_predictions(panel)


@pytest.fixture(scope="module")
def metrics():
    with open(MODELS_DIR / "eval_metrics.json") as f:
        return json.load(f)


# ── Prediction shape and coverage ─────────────────────────────────────────────

def test_predictions_row_count(panel, preds):
    assert len(preds) == len(panel), "Prediction count must match panel row count"


def test_prediction_columns_exist(preds):
    for target in ["load_factor", "rasm"]:
        for suffix in ["ols", "rf", "xgb", "best"]:
            col = f"{target}_{suffix}"
            assert col in preds.columns, f"Missing column: {col}"


def test_no_nan_predictions(preds):
    for col in [c for c in preds.columns if any(s in c for s in ["_ols", "_rf", "_xgb", "_best"])]:
        nulls = preds[col].isna().sum()
        assert nulls == 0, f"{col} has {nulls} NaN predictions"


# ── Prediction value sanity ────────────────────────────────────────────────────

def test_load_factor_predictions_in_range(preds):
    for suffix in ["ols", "rf", "xgb", "best"]:
        col = f"load_factor_{suffix}"
        vals = preds[col]
        assert vals.between(-0.2, 1.5).all(), \
            f"{col}: predictions out of plausible range [{vals.min():.3f}, {vals.max():.3f}]"


def test_rasm_predictions_positive(preds):
    for suffix in ["ols", "rf", "xgb", "best"]:
        col = f"rasm_{suffix}"
        # Allow small negatives for OLS extrapolation, but not extreme
        assert (preds[col] > -0.05).all(), f"{col}: extreme negative predictions"


# ── Model files exist ─────────────────────────────────────────────────────────

def test_model_files_exist():
    for target in ["load_factor", "rasm"]:
        for suffix in ["ols", "rf", "xgb", ""]:
            name = f"{target}_{suffix}_model.pkl" if suffix else f"{target}_model.pkl"
            assert (MODELS_DIR / name).exists(), f"Missing model file: {name}"


def test_models_loadable():
    for target in ["load_factor", "rasm"]:
        for suffix in ["ols", "rf", "xgb"]:
            pipe = joblib.load(MODELS_DIR / f"{target}_{suffix}_model.pkl")
            assert hasattr(pipe, "predict"), f"{target}_{suffix} is not a valid pipeline"


# ── Metric bounds ─────────────────────────────────────────────────────────────

def test_metrics_structure(metrics):
    for target in ["load_factor", "rasm"]:
        assert target in metrics
        for model in ["OLS", "RandomForest", "XGBoost"]:
            assert model in metrics[target]
            m = metrics[target][model]
            assert "mae" in m and "rmse" in m and "r2" in m


def test_mae_positive(metrics):
    for target, models in metrics.items():
        for model, m in models.items():
            if isinstance(m, dict) and "mae" in m:
                assert m["mae"] > 0, f"{target}/{model} MAE must be positive"


def test_rmse_geq_mae(metrics):
    for target, models in metrics.items():
        for model, m in models.items():
            if isinstance(m, dict) and "mae" in m:
                assert m["rmse"] >= m["mae"] - 1e-9, \
                    f"{target}/{model}: RMSE < MAE (impossible)"


def test_rasm_r2_reasonable(metrics):
    """RASM OLS R² must be well above 0.5 — it's a near-linear relationship."""
    r2 = metrics["rasm"]["OLS"]["r2"]
    assert r2 > 0.5, f"RASM OLS R² = {r2:.3f}, expected > 0.5"


# ── Train/test split integrity ────────────────────────────────────────────────

def test_split_boundary(panel):
    train = panel[panel["year"] <= TRAIN_END_YEAR]
    test  = panel[panel["year"] >  TRAIN_END_YEAR]
    assert len(train) > 0 and len(test) > 0
    assert train["year"].max() == TRAIN_END_YEAR
    assert test["year"].min()  == TRAIN_END_YEAR + 1


def test_no_future_in_train(panel):
    train = panel[panel["year"] <= TRAIN_END_YEAR]
    assert (train["year"] <= TRAIN_END_YEAR).all()


# ── SHAP file ─────────────────────────────────────────────────────────────────

def test_shap_file_exists():
    assert (MODELS_DIR / "shap_values.parquet").exists()


def test_shap_top_feature_load_factor():
    shap = pd.read_parquet(MODELS_DIR / "shap_values.parquet")
    lf_shap = shap[shap["target"] == "load_factor"].nlargest(1, "shap_importance")
    top = lf_shap["feature"].iloc[0]
    # Rolling load factor mean should be the dominant feature
    assert "load_factor_roll" in top, f"Unexpected top LF feature: {top}"
