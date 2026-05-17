"""Plotly figure builders for the AIRPRED dashboard."""

import pandas as pd
import plotly.graph_objects as go
from config import DARK_BG, CARD_BG, ACCENT, TEXT_COLOR, TRAIN_END_YEAR

_LAYOUT = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    font=dict(color=TEXT_COLOR, family="monospace"),
    margin=dict(l=50, r=20, t=40, b=40),
    legend=dict(bgcolor=DARK_BG, bordercolor="#30363d", borderwidth=1),
)

_MODEL_COLORS = {
    "ols": "#f78166",
    "rf":  "#3fb950",
    "xgb": "#d2a8ff",
    "best": ACCENT,
}

_CARRIER_COLORS = [
    "#58a6ff", "#3fb950", "#f78166", "#d2a8ff",
    "#ffa657", "#79c0ff", "#56d364", "#ff7b72",
]



def actual_vs_predicted(preds: pd.DataFrame, target: str,
                        carriers: list[str], model_key: str) -> go.Figure:
    """
    Line chart: actual (solid) vs model prediction (dashed) per carrier.
    target: 'load_factor' or 'rasm'
    model_key: 'ols' | 'rf' | 'xgb' | 'best'
    """
    pred_col = f"{target}_{model_key}"
    label    = "Load Factor" if target == "load_factor" else "RASM ($/ASM)"
    yformat  = ".1%" if target == "load_factor" else "$.4f"

    fig = go.Figure()

    for i, carrier in enumerate(carriers):
        color = _CARRIER_COLORS[i % len(_CARRIER_COLORS)]
        df    = preds[preds["carrier"] == carrier].sort_values("period")

        # Actual
        fig.add_trace(go.Scatter(
            x=df["period"], y=df[target],
            name=f"{carrier} actual",
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{carrier}</b> actual<br>{label}: %{{y:{yformat}}}<extra></extra>",
        ))

        # Predicted
        if pred_col in df.columns:
            fig.add_trace(go.Scatter(
                x=df["period"], y=df[pred_col],
                name=f"{carrier} predicted",
                line=dict(color=color, width=1.5, dash="dash"),
                hovertemplate=f"<b>{carrier}</b> predicted<br>{label}: %{{y:{yformat}}}<extra></extra>",
            ))

    # COVID shading — no annotation_text on categorical axis (Plotly bug with string x)
    fig.add_vrect(x0="2020-Q2", x1="2020-Q3",
                  fillcolor="#ff7b72", opacity=0.08, line_width=0)
    fig.add_annotation(x="2020-Q2", y=1.02, xref="x", yref="paper",
                       text="COVID", font_color="#ff7b72", showarrow=False,
                       xanchor="left", font_size=10)

    fig.add_vline(x="2019-Q4", line_dash="dot", line_color="#484f58", line_width=1.5)
    fig.add_annotation(x="2019-Q4", y=1.02, xref="x", yref="paper",
                       text="← train | test →", font_color="#484f58",
                       showarrow=False, xanchor="center", font_size=10)

    fig.update_layout(
        **_LAYOUT,
        title=dict(text=f"{label} — Actual vs Predicted ({model_key.upper()})",
                   font_color=TEXT_COLOR),
        xaxis=dict(title="Quarter", showgrid=False, tickangle=-45,
                   color=TEXT_COLOR, gridcolor="#21262d"),
        yaxis=dict(title=label, showgrid=True, gridcolor="#21262d",
                   tickformat=yformat, color=TEXT_COLOR),
        height=420,
    )
    return fig


def shap_importance(shap_df: pd.DataFrame, target: str, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of mean |SHAP| for top features."""
    df = (
        shap_df[shap_df["target"] == target]
        .nlargest(top_n, "shap_importance")
        .sort_values("shap_importance")
    )

    label = "Load Factor" if target == "load_factor" else "RASM"

    fig = go.Figure(go.Bar(
        x=df["shap_importance"],
        y=df["feature"],
        orientation="h",
        marker_color=ACCENT,
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.5f}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT,
        title=dict(text=f"Top {top_n} Features — {label} (XGBoost SHAP)",
                   font_color=TEXT_COLOR),
        xaxis=dict(title="Mean |SHAP value|", showgrid=True,
                   gridcolor="#21262d", color=TEXT_COLOR),
        yaxis=dict(showgrid=False, color=TEXT_COLOR),
        height=420,
    )
    return fig


def model_comparison(metrics: dict, target: str) -> go.Figure:
    """Grouped bar chart of MAE / RMSE / R² across models."""
    target_metrics = metrics.get(target, {})
    models = [k for k, v in target_metrics.items()
              if isinstance(v, dict) and "mae" in v]
    mae   = [target_metrics[m]["mae"]  for m in models]
    rmse  = [target_metrics[m]["rmse"] for m in models]
    r2    = [target_metrics[m]["r2"]   for m in models]
    r2_nc = [target_metrics[m].get("r2_no_covid", target_metrics[m]["r2"]) for m in models]

    label = "Load Factor" if target == "load_factor" else "RASM"

    fig = go.Figure()
    fig.add_trace(go.Bar(name="MAE",  x=models, y=mae,
                         marker_color=_MODEL_COLORS["ols"],
                         hovertemplate="%{x}<br>MAE: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(name="RMSE", x=models, y=rmse,
                         marker_color=_MODEL_COLORS["rf"],
                         hovertemplate="%{x}<br>RMSE: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(name="R² (full test)", x=models, y=r2,
                         marker_color=_MODEL_COLORS["xgb"],
                         hovertemplate="%{x}<br>R²: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(name="R² (excl. COVID)", x=models, y=r2_nc,
                         marker_color=_MODEL_COLORS["best"],
                         hovertemplate="%{x}<br>R² (no COVID): %{y:.4f}<extra></extra>"))

    fig.update_layout(
        **_LAYOUT,
        barmode="group",
        title=dict(text=f"Model Comparison — {label}", font_color=TEXT_COLOR),
        xaxis=dict(color=TEXT_COLOR, showgrid=False),
        yaxis=dict(color=TEXT_COLOR, showgrid=True, gridcolor="#21262d"),
        height=350,
    )
    return fig


def forecast_gauge(value: float, target: str) -> go.Figure:
    """Single-value indicator for forward forecast output."""
    if target == "load_factor":
        label  = "Load Factor"
        ref    = 0.83
        suffix = "%"
        disp   = value * 100
        rmax   = 100
    else:
        label  = "RASM"
        ref    = 0.13
        suffix = " $/ASM"
        disp   = value
        rmax   = 0.30

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=disp,
        delta=dict(reference=ref * (100 if target == "load_factor" else 1),
                   valueformat=".2f"),
        number=dict(suffix=suffix, font=dict(color=ACCENT, size=40)),
        title=dict(text=label, font=dict(color=TEXT_COLOR)),
        gauge=dict(
            axis=dict(range=[0, rmax], tickcolor=TEXT_COLOR),
            bar=dict(color=ACCENT),
            bgcolor=DARK_BG,
            bordercolor="#30363d",
            steps=[
                dict(range=[0, rmax * 0.6],  color="#21262d"),
                dict(range=[rmax * 0.6, rmax * 0.85], color="#2d333b"),
                dict(range=[rmax * 0.85, rmax], color="#2d3f2d"),
            ],
        ),
    ))
    fig.update_layout(**_LAYOUT, height=280)
    return fig
