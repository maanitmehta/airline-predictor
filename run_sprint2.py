"""Sprint 2 runner — feature engineering pipeline."""

import sys
from features.build import build

if __name__ == "__main__":
    force = "--force" in sys.argv
    panel = build(force=force)
    print()
    print("Feature columns:")
    for col in sorted(panel.columns):
        dtype = str(panel[col].dtype)
        print(f"  {col:<35} {dtype}")
