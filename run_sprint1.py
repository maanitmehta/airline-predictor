"""Sprint 1 pipeline: fetch all raw data then validate."""

import sys
from data.bts_financial import fetch_bts_financial
from data.bts_t100 import fetch_bts_t100
from data.fred_macro import fetch_fred_macro
from data.validate import run_all

if __name__ == "__main__":
    force = "--force" in sys.argv

    print("── BTS Financial ──────────────────────────")
    fetch_bts_financial(force=force)

    print("\n── BTS T-100 ──────────────────────────────")
    fetch_bts_t100(force=force)

    print("\n── FRED Macro ─────────────────────────────")
    fetch_fred_macro(force=force)

    print("\n── Validation ─────────────────────────────")
    sys.exit(run_all())
