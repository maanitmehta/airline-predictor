"""Central configuration for AIRPRED — Airline Load Factor & Revenue Yield Prediction."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FEATURES_DIR = ROOT / "features"
MODELS_DIR = ROOT / "models"

# ── AIRPRED-8: Carrier universe ────────────────────────────────────────────────
CARRIER_MAP = {
    "AA": "American Airlines",
    "DL": "Delta Air Lines",
    "UA": "United Airlines",
    "WN": "Southwest Airlines",
    "AS": "Alaska Airlines",
    "B6": "JetBlue Airways",
    "NK": "Spirit Airlines",
    "F9": "Frontier Airlines",
}
CARRIERS = list(CARRIER_MAP.keys())

# BTS internal numeric airline ID → IATA code mapping
# Verified from datahub.transportation.gov/resource/6mpe-e53g (Form 41, Q1-2023 RPM cross-ref)
BTS_AIRLINE_ID_MAP = {
    "19805": "AA",   # American Airlines  ~47B RPMs Q1-2023
    "19790": "DL",   # Delta Air Lines    ~47B RPMs Q1-2023
    "19977": "UA",   # United Airlines    ~49B RPMs Q1-2023
    "19393": "WN",   # Southwest Airlines ~30B RPMs Q1-2023
    "19930": "AS",   # Alaska Airlines    ~12B RPMs Q1-2023
    "20409": "B6",   # JetBlue Airways    ~13B RPMs Q1-2023
    "20416": "NK",   # Spirit Airlines    ~11B RPMs Q1-2023
    "20436": "F9",   # Frontier Airlines  ~7B  RPMs Q1-2023
}

# ── BTS endpoints (Socrata — old transtats API is defunct) ────────────────────
# Form 41 quarterly financials: revenues, RPMs, ASMs, yield per carrier
BTS_FINANCIAL_URL = "https://datahub.transportation.gov/resource/6mpe-e53g.json"

# Form 41 item IDs we need
BTS_ITEMS = {
    "1":  "op_revenues",      # Operating Revenues ($)
    "5":  "rpms",             # Revenue Passenger Miles
    "6":  "asms",             # Available Seat Miles
    "13": "prasm",            # Passenger Revenue per RPM (yield proxy)
}

# T-100 annual summary by carrier (domestic load factor, annual only)
BTS_T100_URL = "https://data.bts.gov/resource/q4tb-tbff.json"

# T-100 full carrier names → IATA code mapping
BTS_T100_CARRIER_NAMES = {
    "American Airlines Inc.":  "AA",
    "Delta Air Lines Inc.":    "DL",
    "United Air Lines Inc.":   "UA",
    "Southwest Airlines Co.":  "WN",
    "Alaska Airlines Inc.":    "AS",
    "JetBlue Airways":         "B6",
    "Spirit Air Lines":        "NK",
    "Frontier Airlines Inc.":  "F9",
}

# Date range for data collection
BTS_START_YEAR = 2000
BTS_END_YEAR = 2024

# ── FRED series ────────────────────────────────────────────────────────────────
FRED_SERIES = {
    "gdp_growth":       "A191RL1Q225SBEA",  # Real GDP growth rate (quarterly, %)
    "cpi":              "CPIAUCSL",          # CPI All Urban Consumers (monthly → quarterly)
    "oil_price":        "DCOILWTICO",        # WTI crude oil spot price (daily → quarterly)
    "unemployment":     "UNRATE",            # Unemployment rate (monthly → quarterly)
    "consumer_conf":    "UMCSENT",           # U Michigan consumer sentiment (monthly → quarterly)
    "jet_fuel":         "DJFUELUSGULF",      # US Gulf jet fuel price (weekly → quarterly)
}
FRED_START = "2000-01-01"
FRED_END = "2024-12-31"

# ── Target variables ───────────────────────────────────────────────────────────
TARGET_LOAD_FACTOR = "load_factor"
TARGET_RASM = "rasm"
TARGETS = [TARGET_LOAD_FACTOR, TARGET_RASM]

# ── Feature engineering ────────────────────────────────────────────────────────
LAG_QUARTERS = [1, 2, 4]          # lags to generate for macro variables
ROLLING_WINDOWS = [4, 8]          # rolling mean/std windows (in quarters)
SEASONALITY_DUMMIES = True

# ── Model hyperparameters (defaults — tuned in AIRPRED-19/20) ─────────────────
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_leaf": 5,
    "random_state": 42,
}

XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

CV_SPLITS = 5

# ── Train / test split ─────────────────────────────────────────────────────────
TRAIN_END_YEAR = 2019       # train on 2000–2019; test on 2020–2024
COVID_QUARTERS = [           # flag as structural-break quarters in dashboard
    "2020-Q2", "2020-Q3",
]

# ── Dashboard ──────────────────────────────────────────────────────────────────
DASH_PORT = 8052
DASH_TITLE = "AIRPRED — Airline Load Factor & Revenue Yield Predictor"
DARK_BG = "#0d1117"
CARD_BG = "#161b22"
ACCENT = "#58a6ff"
TEXT_COLOR = "#c9d1d9"
