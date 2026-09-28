"""Compare logged experiment runs side-by-side.

Usage
-----
::

    python training/compare_experiments.py
    python training/compare_experiments.py --metric f1_mean --top 5
"""

from __future__ import annotations

import argparse

from app.ml.experiment_tracker import ExperimentTracker


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare experiment runs")
    ap.add_argument(
        "--metric", default="roc_auc_mean",
        help="CV metric to sort by (default: roc_auc_mean)",
    )
    ap.add_argument(
        "--top", type=int, default=10,
        help="Number of experiments to show (default: 10)",
    )
    args = ap.parse_args()

    tracker = ExperimentTracker()
    experiments = tracker.list_experiments(sort_by=args.metric, descending=True)

    if not experiments:
        print("No experiments logged yet. Run training/train.py first.")
        return

    print("=" * 100)
    print(f"  EXPERIMENT COMPARISON  (sorted by {args.metric}, top {args.top})")
    print("=" * 100)

    # Header
    cols = [
        ("Run ID", 20),
        ("AUC", 8),
        ("F1", 8),
        ("Acc", 8),
        ("Brier", 8),
        ("Thresh", 8),
        ("Rows", 6),
        ("Time(s)", 8),
        ("Source", 20),
    ]
    header = "  ".join(f"{name:<{width}}" for name, width in cols)
    print(f"\n  {header}")
    print("  " + "-" * len(header))

    for exp in experiments[: args.top]:
        cv = exp.get("cv_metrics", {})
        run_id = exp.get("run_id", "?")
        auc = cv.get("roc_auc_mean")
        f1 = cv.get("f1_mean")
        acc = cv.get("accuracy_mean")
        brier = cv.get("brier_score_mean")
        thresh = cv.get("optimal_threshold")
        rows = exp.get("training_rows", 0)
        duration = exp.get("training_duration_seconds", 0)
        notes = exp.get("notes", "")[:20]

        def fmt(v, prec=4):
            return f"{v:.{prec}f}" if v is not None else "N/A"

        vals = [
            (run_id, 20),
            (fmt(auc), 8),
            (fmt(f1), 8),
            (fmt(acc), 8),
            (fmt(brier), 8),
            (fmt(thresh), 8),
            (str(rows), 6),
            (fmt(duration, 1), 8),
            (notes, 20),
        ]
        row = "  ".join(f"{val:<{width}}" for val, width in vals)
        print(f"  {row}")

    # Best experiment details
    best = experiments[0]
    print(f"\n  BEST RUN: {best.get('run_id', '?')}")
    print(f"  Git commit: {best.get('git_commit', 'N/A')}")
    print(f"  Data hash: {best.get('data_hash', 'N/A')[:16]}...")

    # Top features from best run
    importance = best.get("feature_importance", {})
    if importance:
        print(f"\n  Top 5 features (best run):")
        for i, (name, val) in enumerate(list(importance.items())[:5]):
            print(f"    {i + 1}. {name:<25} {val:.4f}")

    # Key hyperparameters from best run
    hp = best.get("hyperparameters", {})
    if hp:
        print(f"\n  Key hyperparameters (best run):")
        for key in ["learning_rate", "max_depth", "num_leaves", "n_components",
                     "max_features", "colsample_bytree", "subsample"]:
            if key in hp:
                print(f"    {key}: {hp[key]}")

    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
