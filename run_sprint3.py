"""Sprint 3 runner — train, evaluate, serialise all models."""

import sys
from models.train import run

if __name__ == "__main__":
    force = "--force" in sys.argv
    metrics = run(force=force)

    print("\n\n" + "=" * 55)
    print("  FINAL METRICS SUMMARY")
    print("=" * 55)
    for target, models in metrics.items():
        print(f"\n  {target.upper()}")
        print(f"  {'Model':<14} {'MAE':>8} {'RMSE':>8} {'R²':>7}")
        print(f"  {'-'*40}")
        for model, m in models.items():
            if isinstance(m, dict) and "mae" in m:
                print(f"  {model:<14} {m['mae']:>8.4f} {m['rmse']:>8.4f} {m['r2']:>7.4f}")
