"""Dashboard data layer — load panel, generate predictions, run forward forecast."""

import json
import joblib
import numpy as np
import pandas as pd
from config import FEATURES_DIR, MODELS_DIR, TRAIN_END_YEAR

_EXCLUDE = {"carrier", "period", "year", "quarter",
            "asms", "rpms", "op_revenues", "prasm",
            "load_factor", "rasm"}

_MODEL_KEYS = {"OLS": "ols", "RandomForest": "rf", "XGBoost": "xgb"}


def _feature_cols(target: str, panel: pd.DataFrame) -> list[str]:
    drop = _EXCLUDE | {target}
    return [c for c in panel.columns if c not in drop]


def _build_X(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    feat_cols = _feature_cols(target, panel)
    dummies = pd.get_dummies(panel["carrier"], prefix="carrier", drop_first=False)
    return pd.concat([panel[feat_cols].reset_index(drop=True),
                      dummies.reset_index(drop=True)], axis=1)


# ── Public loaders ─────────────────────────────────────────────────────────────

def load_panel() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_DIR / "features_panel.parquet")


def load_metrics() -> dict:
    path = MODELS_DIR / "eval_metrics.json"
    with open(path) as f:
        return json.load(f)


def load_shap() -> pd.DataFrame:
    return pd.read_parquet(MODELS_DIR / "shap_values.parquet")


def generate_predictions(panel: pd.DataFrame) -> pd.DataFrame:
    """Run all serialised models on the full panel; return actuals + preds."""
    result = panel[["carrier", "year", "quarter", "period",
                    "load_factor", "rasm", "is_covid"]].copy()
    result["split"] = np.where(result["year"] <= TRAIN_END_YEAR, "Train", "Test")

    for target in ["load_factor", "rasm"]:
        X = _build_X(panel, target)
        for _, suffix in _MODEL_KEYS.items():
            path = MODELS_DIR / f"{target}_{suffix}_model.pkl"
            if path.exists():
                pipe = joblib.load(path)
                result[f"{target}_{suffix}"] = pipe.predict(X)
        # "best" model
        best_path = MODELS_DIR / f"{target}_model.pkl"
        if best_path.exists():
            result[f"{target}_best"] = joblib.load(best_path).predict(X)

    return result


def run_forecast(carrier: str, gdp: float, oil: float,
                 unemp: float, conf: float, jet: float,
                 quarter: int) -> dict:
    """
    Forward forecast for next quarter.

    Uses the most recent available row for `carrier` as the base, overrides
    macro inputs with user-supplied values, adjusts the seasonality dummy,
    and runs through the best saved model for each target.
    """
    panel = load_panel()
    base = (
        panel[panel["carrier"] == carrier]
        .sort_values(["year", "quarter"])
        .iloc[[-1]]
        .copy()
    )

    # Override macro inputs
    macro_map = {
        "gdp_growth": gdp, "oil_price": oil,
        "unemployment": unemp, "consumer_conf": conf, "jet_fuel": jet,
    }
    for col, val in macro_map.items():
        if col in base.columns:
            base[col] = val

    # Override seasonality
    for q in range(2, 5):
        base[f"q{q}"] = int(quarter == q)

    # For lag features: use existing values from the last row as proxies
    # (lags represent prior quarters which are already observed)

    # Build carrier dummies for full carrier universe (model was trained on all 8)
    from config import CARRIERS as ALL_CARRIERS
    for c in ALL_CARRIERS:
        base[f"carrier_{c}"] = int(carrier == c)

    results = {}
    for target in ["load_factor", "rasm"]:
        best_path = MODELS_DIR / f"{target}_model.pkl"
        if not best_path.exists():
            continue
        pipe = joblib.load(best_path)
        # Read exact column order the imputer was fitted on
        expected_cols = list(pipe.named_steps["impute"].feature_names_in_)
        row = {}
        for col in expected_cols:
            if col in base.columns:
                row[col] = float(base[col].iloc[0])
            elif col.startswith("carrier_"):
                c = col.split("_", 1)[1]
                row[col] = int(carrier == c)
            else:
                row[col] = 0.0
        X = pd.DataFrame([row])[expected_cols]
        results[target] = round(float(pipe.predict(X)[0]), 4)

    return results
