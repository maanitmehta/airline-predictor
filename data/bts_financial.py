"""AIRPRED-5: BTS Form 41 quarterly financials via datahub.transportation.gov (Socrata)."""

import requests
import pandas as pd
from config import (
    DATA_RAW, BTS_FINANCIAL_URL, BTS_AIRLINE_ID_MAP,
    BTS_ITEMS, BTS_START_YEAR, BTS_END_YEAR,
)  # DATA_RAW is a pathlib.Path — no need to import Path directly

OUTPUT = DATA_RAW / "bts_financial.csv"
_PAGE = 50_000
_HEADERS = {"User-Agent": "AIRPRED research project"}

AIRLINE_IDS = list(BTS_AIRLINE_ID_MAP.keys())
ITEM_IDS    = list(BTS_ITEMS.keys())


def _fetch_all() -> pd.DataFrame:
    """Download all rows for our carriers and items in one batched Socrata query."""
    ids_clause  = " OR ".join(f'airlineid="{aid}"' for aid in AIRLINE_IDS)
    items_clause = " OR ".join(f'item_id="{iid}"' for iid in ITEM_IDS)
    where = (
        f"({ids_clause}) AND ({items_clause})"
        f" AND period_type='Q'"
        f" AND year >= '{BTS_START_YEAR}' AND year <= '{BTS_END_YEAR}'"
    )

    frames, offset = [], 0
    session = requests.Session()
    session.headers.update(_HEADERS)

    while True:
        params = {
            "$where":  where,
            "$select": "airlineid,year,quarter,item_id,val",
            "$limit":  _PAGE,
            "$offset": offset,
            "$order":  "airlineid,year,quarter,item_id",
        }
        r = session.get(BTS_FINANCIAL_URL, params=params, timeout=60)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        frames.append(pd.DataFrame(batch))
        print(f"  fetched {offset + len(batch)} rows...", end="\r", flush=True)
        if len(batch) < _PAGE:
            break
        offset += _PAGE

    print()
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _pivot_and_derive(raw: pd.DataFrame) -> pd.DataFrame:
    """Long → wide, derive load_factor and rasm."""
    raw["year"]    = pd.to_numeric(raw["year"],    errors="coerce").astype("Int64")
    raw["quarter"] = pd.to_numeric(raw["quarter"], errors="coerce").astype("Int64")
    raw["val"]     = pd.to_numeric(raw["val"],     errors="coerce")

    raw["carrier"] = raw["airlineid"].map(BTS_AIRLINE_ID_MAP)

    # Pivot item_id into columns
    wide = raw.pivot_table(
        index=["carrier", "year", "quarter"],
        columns="item_id",
        values="val",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None

    rename = {iid: name for iid, name in BTS_ITEMS.items() if iid in wide.columns}
    wide = wide.rename(columns=rename)

    # Derived metrics
    if "rpms" in wide.columns and "asms" in wide.columns:
        wide["load_factor"] = (
            wide["rpms"] / wide["asms"].replace(0, float("nan"))
        ).clip(0, 1)

    if "op_revenues" in wide.columns and "asms" in wide.columns:
        wide["rasm"] = wide["op_revenues"] / wide["asms"].replace(0, float("nan"))

    wide["period"] = wide["year"].astype(str) + "-Q" + wide["quarter"].astype(str)
    return wide.sort_values(["carrier", "year", "quarter"]).reset_index(drop=True)


def fetch_bts_financial(force: bool = False) -> pd.DataFrame:
    if OUTPUT.exists() and not force:
        print(f"[bts_financial] Using cached {OUTPUT}")
        return pd.read_csv(OUTPUT)

    print("[bts_financial] Fetching from datahub.transportation.gov...")
    raw = _fetch_all()
    if raw.empty:
        print("[bts_financial] No data returned.")
        return pd.DataFrame()

    df = _pivot_and_derive(raw)
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"[bts_financial] Saved {len(df)} rows → {OUTPUT}")
    return df


if __name__ == "__main__":
    fetch_bts_financial(force=True)
