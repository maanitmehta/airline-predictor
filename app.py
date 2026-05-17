"""AIRPRED — Airline Load Factor & Revenue Yield Predictor  (port 8052)."""

import pandas as pd
import dash
import dash_bootstrap_components as dbc
from dash import dcc, html, dash_table, Input, Output, State, callback
from dashboard.data import load_panel, load_metrics, load_shap, generate_predictions, run_forecast
from dashboard.charts import actual_vs_predicted, shap_importance, model_comparison, forecast_gauge
from config import DARK_BG, CARD_BG, ACCENT, TEXT_COLOR, DASH_PORT, DASH_TITLE, CARRIER_MAP

# ── Bootstrap + dark theme ────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    suppress_callback_exceptions=True,
    title=DASH_TITLE,
)

# ── Data load (once at startup) ───────────────────────────────────────────────
PANEL   = load_panel()
PANEL["year"] = PANEL["year"].astype(int)
METRICS = load_metrics()
SHAP_DF = load_shap()
PREDS   = generate_predictions(PANEL)
PREDS["year"] = PREDS["year"].astype(int)

CARRIERS_ALL  = sorted(PANEL["carrier"].unique())
PERIODS_ALL   = sorted(PANEL["period"].unique())
YEARS_ALL     = [int(y) for y in sorted(PANEL["year"].unique())]

# ── Style helpers ─────────────────────────────────────────────────────────────
_CARD  = {"backgroundColor": CARD_BG, "border": "1px solid #30363d",
           "borderRadius": "8px", "padding": "16px", "marginBottom": "16px"}
_LABEL = {"color": TEXT_COLOR, "fontSize": "13px", "fontFamily": "monospace",
          "marginBottom": "4px"}
_HDR   = {"color": ACCENT, "fontFamily": "monospace", "fontWeight": "700"}

# ── AIRPRED-25: Controls ──────────────────────────────────────────────────────
controls = dbc.Card(
    dbc.CardBody([
        dbc.Row([
            dbc.Col([
                html.P("Carriers", style=_LABEL),
                dcc.Dropdown(
                    id="carrier-select",
                    options=[{"label": f"{c} — {CARRIER_MAP[c]}", "value": c}
                             for c in CARRIERS_ALL],
                    value=CARRIERS_ALL,
                    multi=True,
                    style={"backgroundColor": DARK_BG, "color": TEXT_COLOR},
                    className="dark-dropdown",
                ),
            ], md=4),
            dbc.Col([
                html.P("Year range", style=_LABEL),
                dcc.RangeSlider(
                    id="year-slider",
                    min=YEARS_ALL[0], max=YEARS_ALL[-1],
                    value=[YEARS_ALL[0], YEARS_ALL[-1]],
                    marks={y: {"label": str(y), "style": {"color": TEXT_COLOR}}
                           for y in YEARS_ALL if y % 4 == 0},
                    step=1, tooltip={"placement": "bottom"},
                ),
            ], md=5, style={"paddingTop": "8px"}),
            dbc.Col([
                html.P("Prediction model", style=_LABEL),
                dbc.RadioItems(
                    id="model-select",
                    options=[
                        {"label": "Best", "value": "best"},
                        {"label": "OLS",  "value": "ols"},
                        {"label": "RF",   "value": "rf"},
                        {"label": "XGB",  "value": "xgb"},
                    ],
                    value="best",
                    inline=True,
                    className="model-btn-group",
                ),
            ], md=3),
        ]),
    ]),
    style=_CARD,
)

# ── KPI summary cards ─────────────────────────────────────────────────────────
kpi_row = html.Div(id="kpi-row", style={"marginBottom": "16px"})

# ── AIRPRED-26/27: Actual vs Predicted charts (with loading spinners) ──────────
charts_row = dbc.Row([
    dbc.Col(dcc.Loading(dcc.Graph(id="lf-chart"),   color=ACCENT, type="dot"), md=6),
    dbc.Col(dcc.Loading(dcc.Graph(id="rasm-chart"), color=ACCENT, type="dot"), md=6),
])

# ── AIRPRED-28: SHAP importance ───────────────────────────────────────────────
shap_row = dbc.Row([
    dbc.Col([
        dbc.Card(dbc.CardBody([
            dbc.Row([
                dbc.Col(html.H6("Feature Importance (SHAP)", style=_HDR), md=8),
                dbc.Col(dcc.Dropdown(
                    id="shap-target",
                    options=[{"label": "Load Factor", "value": "load_factor"},
                             {"label": "RASM",        "value": "rasm"}],
                    value="load_factor", clearable=False,
                    style={"backgroundColor": DARK_BG, "fontSize": "12px"},
                ), md=4),
            ]),
            dcc.Loading(dcc.Graph(id="shap-chart"), color=ACCENT, type="dot"),
        ]), style=_CARD),
    ], md=6),

    # ── AIRPRED-29: Model comparison ─────────────────────────────────────────
    dbc.Col([
        dbc.Card(dbc.CardBody([
            dbc.Row([
                dbc.Col(html.H6("Model Comparison", style=_HDR), md=8),
                dbc.Col(dcc.Dropdown(
                    id="comp-target",
                    options=[{"label": "Load Factor", "value": "load_factor"},
                             {"label": "RASM",        "value": "rasm"}],
                    value="load_factor", clearable=False,
                    style={"backgroundColor": DARK_BG, "fontSize": "12px"},
                ), md=4),
            ]),
            dcc.Loading(dcc.Graph(id="comp-chart"), color=ACCENT, type="dot"),
        ]), style=_CARD),
    ], md=6),
])

# ── AIRPRED-30: Forward Forecast ──────────────────────────────────────────────
forecast_panel = dbc.Card(dbc.CardBody([
    dbc.Row([
        dbc.Col(html.H6("Forward Forecast — Next Quarter", style=_HDR), md=12),
    ], className="mb-3"),
    dbc.Row([
        dbc.Col([
            html.P("Carrier", style=_LABEL),
            dcc.Dropdown(
                id="fc-carrier",
                options=[{"label": f"{c} — {CARRIER_MAP[c]}", "value": c}
                         for c in CARRIERS_ALL],
                value="AA", clearable=False,
                style={"backgroundColor": DARK_BG},
            ),
        ], md=2),
        dbc.Col([
            html.P(id="fc-gdp-label", style=_LABEL),
            dcc.Slider(id="fc-gdp", min=-5, max=8, step=0.1, value=2.5,
                       marks={v: {"label": f"{v}%", "style": {"color": TEXT_COLOR}}
                              for v in range(-5, 9, 2)},
                       tooltip={"placement": "bottom"}),
        ], md=2),
        dbc.Col([
            html.P(id="fc-oil-label", style=_LABEL),
            dcc.Slider(id="fc-oil", min=30, max=140, step=1, value=80,
                       marks={v: {"label": f"${v}", "style": {"color": TEXT_COLOR}}
                              for v in range(30, 141, 20)},
                       tooltip={"placement": "bottom"}),
        ], md=2),
        dbc.Col([
            html.P(id="fc-unemp-label", style=_LABEL),
            dcc.Slider(id="fc-unemp", min=2, max=15, step=0.1, value=4.0,
                       marks={v: {"label": f"{v}%", "style": {"color": TEXT_COLOR}}
                              for v in range(2, 16, 2)},
                       tooltip={"placement": "bottom"}),
        ], md=2),
        dbc.Col([
            html.P(id="fc-conf-label", style=_LABEL),
            dcc.Slider(id="fc-conf", min=50, max=130, step=1, value=95,
                       marks={v: {"label": str(v), "style": {"color": TEXT_COLOR}}
                              for v in range(50, 131, 20)},
                       tooltip={"placement": "bottom"}),
        ], md=2),
        dbc.Col([
            html.P("Quarter", style=_LABEL),
            dcc.Dropdown(
                id="fc-quarter",
                options=[{"label": f"Q{q}", "value": q} for q in range(1, 5)],
                value=1, clearable=False,
                style={"backgroundColor": DARK_BG},
            ),
        ], md=2),
    ], className="mb-3"),
    dbc.Row([
        dbc.Col(dcc.Graph(id="fc-lf-gauge"),   md=6),
        dbc.Col(dcc.Graph(id="fc-rasm-gauge"),  md=6),
    ]),
]), style=_CARD)

# ── AIRPRED-31: Predictions table + CSV export ────────────────────────────────
table_panel = dbc.Card(dbc.CardBody([
    dbc.Row([
        dbc.Col(html.H6("Predictions Table", style=_HDR), md=9),
        dbc.Col(
            dbc.Button("⬇ Export CSV", id="export-btn", color="primary", size="sm",
                       style={"fontFamily": "monospace"}),
            md=3, className="text-end",
        ),
    ], className="mb-2"),
    dcc.Download(id="download-csv"),
    html.Div(id="table-container"),
]), style=_CARD)

# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = dbc.Container([
    dbc.Row(dbc.Col(html.H3(DASH_TITLE, style={**_HDR, "fontSize": "20px",
                                                "padding": "20px 0 12px"}), md=12)),
    controls,
    kpi_row,
    charts_row,
    shap_row,
    forecast_panel,
    table_panel,
], fluid=True, style={"backgroundColor": DARK_BG, "minHeight": "100vh", "padding": "0 20px"})


# ── Callbacks ─────────────────────────────────────────────────────────────────

def _kpi_card(label: str, value: str, delta=None, delta_fmt: str = "") -> dbc.Col:
    delta_el = html.Div()
    if delta is not None and delta_fmt:
        delta_cls = "kpi-delta-pos" if delta >= 0 else "kpi-delta-neg"
        arrow     = "▲" if delta >= 0 else "▼"
        delta_el  = html.Div(f"{arrow} {delta_fmt} YoY", className=delta_cls)
    return dbc.Col(
        html.Div([
            html.Div(value,   className="kpi-value"),
            delta_el,
            html.Div(label,   className="kpi-label"),
        ], className="kpi-card"),
        md=3,
    )


@callback(
    Output("kpi-row", "children"),
    Input("carrier-select", "value"),
    Input("year-slider",    "value"),
)
def update_kpis(carriers, year_range):
    if not carriers:
        carriers = CARRIERS_ALL
    df = PREDS[PREDS["carrier"].isin(carriers) & PREDS["year"].between(year_range[0], year_range[1])]
    if df.empty:
        return []

    latest_period = df["period"].max()
    prev_year     = f"{int(latest_period[:4]) - 1}{latest_period[4:]}"

    latest  = df[df["period"] == latest_period][["load_factor", "rasm"]].mean()
    prev    = df[df["period"] == prev_year][["load_factor", "rasm"]].mean()

    lf      = latest.get("load_factor", float("nan"))
    rasm    = latest.get("rasm",        float("nan"))
    lf_d    = lf   - prev.get("load_factor", lf)
    rasm_d  = rasm - prev.get("rasm",        rasm)

    return dbc.Row([
        _kpi_card("Load Factor",       f"{lf * 100:.1f}%",    lf_d,   f"{lf_d * 100:+.1f}pp"),
        _kpi_card("RASM",              f"${rasm:.4f}",         rasm_d, f"{rasm_d * 100:+.2f}¢"),
        _kpi_card("Latest Quarter",    latest_period),
        _kpi_card("Carriers selected", str(len(carriers))),
    ])


@callback(
    Output("lf-chart",   "figure"),
    Output("rasm-chart", "figure"),
    Input("carrier-select", "value"),
    Input("year-slider",    "value"),
    Input("model-select",   "value"),
)
def update_prediction_charts(carriers, year_range, model_key):
    if not carriers:
        carriers = CARRIERS_ALL
    filtered = PREDS[
        PREDS["carrier"].isin(carriers) &
        PREDS["year"].between(year_range[0], year_range[1])
    ]
    lf_fig   = actual_vs_predicted(filtered, "load_factor", carriers, model_key)
    rasm_fig = actual_vs_predicted(filtered, "rasm",        carriers, model_key)
    return lf_fig, rasm_fig


@callback(
    Output("shap-chart", "figure"),
    Input("shap-target", "value"),
)
def update_shap(target):
    return shap_importance(SHAP_DF, target)


@callback(
    Output("comp-chart", "figure"),
    Input("comp-target", "value"),
)
def update_comparison(target):
    return model_comparison(METRICS, target)


@callback(
    Output("fc-gdp-label",  "children"),
    Output("fc-oil-label",  "children"),
    Output("fc-unemp-label","children"),
    Output("fc-conf-label", "children"),
    Input("fc-gdp",  "value"),
    Input("fc-oil",  "value"),
    Input("fc-unemp","value"),
    Input("fc-conf", "value"),
)
def update_slider_labels(gdp, oil, unemp, conf):
    return (f"GDP Growth: {gdp:.1f}%", f"WTI Oil: ${oil}/bbl",
            f"Unemployment: {unemp:.1f}%", f"Consumer Conf: {conf}")


@callback(
    Output("fc-lf-gauge",   "figure"),
    Output("fc-rasm-gauge", "figure"),
    Input("fc-carrier", "value"),
    Input("fc-gdp",     "value"),
    Input("fc-oil",     "value"),
    Input("fc-unemp",   "value"),
    Input("fc-conf",    "value"),
    Input("fc-quarter", "value"),
)
def update_forecast(carrier, gdp, oil, unemp, conf, quarter):
    # jet fuel approximated from oil price (roughly 1.3× WTI in $/gallon proxy)
    jet = oil * 0.034
    result = run_forecast(carrier, gdp, oil, unemp, conf, jet, quarter)
    lf   = result.get("load_factor", 0.80)
    rasm = result.get("rasm", 0.13)
    return forecast_gauge(lf, "load_factor"), forecast_gauge(rasm, "rasm")


@callback(
    Output("table-container", "children"),
    Input("carrier-select", "value"),
    Input("year-slider",    "value"),
    Input("model-select",   "value"),
)
def update_table(carriers, year_range, model_key):
    if not carriers:
        carriers = CARRIERS_ALL
    cols = ["carrier", "period", "load_factor", f"load_factor_{model_key}",
            "rasm", f"rasm_{model_key}", "is_covid", "split"]
    existing = [c for c in cols if c in PREDS.columns]
    df = PREDS[
        PREDS["carrier"].isin(carriers) &
        PREDS["year"].between(year_range[0], year_range[1])
    ][existing].copy()

    rename = {
        f"load_factor_{model_key}": "lf_pred",
        f"rasm_{model_key}":        "rasm_pred",
    }
    df = df.rename(columns=rename)
    for col in ["load_factor", "lf_pred"]:
        if col in df.columns:
            df[col] = df[col].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    for col in ["rasm", "rasm_pred"]:
        if col in df.columns:
            df[col] = df[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")

    return dash_table.DataTable(
        data=df.to_dict("records"),
        columns=[{"name": c, "id": c} for c in df.columns],
        style_table={"overflowX": "auto"},
        style_cell={"backgroundColor": DARK_BG, "color": TEXT_COLOR,
                    "fontFamily": "monospace", "fontSize": "12px",
                    "border": "1px solid #30363d", "padding": "6px 10px"},
        style_header={"backgroundColor": CARD_BG, "color": ACCENT,
                      "fontWeight": "bold", "border": "1px solid #30363d"},
        style_data_conditional=[
            {"if": {"filter_query": '{is_covid} = 1'},
             "backgroundColor": "#2d1b1b", "color": "#ff7b72"},
            {"if": {"filter_query": '{split} = "Test"'},
             "backgroundColor": "#1c2128"},
        ],
        page_size=20,
        sort_action="native",
        filter_action="native",
    )


@callback(
    Output("download-csv", "data"),
    Input("export-btn", "n_clicks"),
    State("carrier-select", "value"),
    State("year-slider",    "value"),
    State("model-select",   "value"),
    prevent_initial_call=True,
)
def export_csv(_n_clicks, carriers, year_range, model_key):
    if not carriers:
        carriers = CARRIERS_ALL
    df = PREDS[
        PREDS["carrier"].isin(carriers) &
        PREDS["year"].between(year_range[0], year_range[1])
    ].copy()
    # Export only the selected model's predictions, not all 8 prediction columns
    keep = ["carrier", "period", "year", "quarter", "split", "is_covid",
            "load_factor", f"load_factor_{model_key}",
            "rasm",        f"rasm_{model_key}"]
    df = df[[c for c in keep if c in df.columns]]
    df = df.rename(columns={
        f"load_factor_{model_key}": "load_factor_pred",
        f"rasm_{model_key}":        "rasm_pred",
    })
    return dcc.send_data_frame(df.to_csv, "airpred_predictions.csv", index=False)


# Expose Flask server for gunicorn: `gunicorn app:server`
server = app.server

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", DASH_PORT))
    debug = os.environ.get("DASH_DEBUG", "false").lower() == "true"
    app.run(debug=debug, host="0.0.0.0", port=port)
