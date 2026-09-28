"""Bayesian hyperparameter optimization via Optuna.

Searches over TF-IDF, SVD, and LightGBM parameters using
stratified k-fold cross-validation with ROC-AUC as the objective.

Usage
-----
Bootstrap data (quick test)::

    python training/optimize.py --n-trials 10

With labeled CSV::

    python training/optimize.py --csv data/matches.csv --n-trials 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold

# Suppress Optuna info logs by default
optuna.logging.set_verbosity(optuna.logging.WARNING)

from app.config import settings
from app.ml.model import CompatibilityModel
from app.ml.metrics import compute_classification_metrics


def _load_data(csv_path: str | None):
    """Load data using the same loaders as train.py."""
    # Import here to avoid circular issues at module level
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from training.train import bootstrap, from_csv
    if csv_path:
        return from_csv(csv_path)
    return bootstrap()


def create_objective(
    rows: list[dict],
    labels: list[int],
    n_splits: int = 5,
):
    """Return an Optuna objective function that evaluates a parameter set."""

    y = np.array(labels)

    def objective(trial: optuna.Trial) -> float:
        params = {
            # TF-IDF
            "max_features": trial.suggest_int("max_features", 5000, 30000, step=5000),
            "max_df": trial.suggest_float("max_df", 0.8, 1.0, step=0.05),
            "min_df": trial.suggest_int("min_df", 1, 5),
            "ngram_range": trial.suggest_categorical(
                "ngram_range", ["(1, 1)", "(1, 2)"],
            ),
            # SVD
            "n_components": trial.suggest_int("n_components", 50, 300, step=50),
            # LightGBM
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True,
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.5, 1.0, step=0.1,
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0, step=0.5),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0, step=0.5),
        }

        # Parse ngram_range string back to tuple
        ngram_str = params.pop("ngram_range")
        if ngram_str == "(1, 1)":
            params["ngram_range"] = (1, 1)
        else:
            params["ngram_range"] = (1, 2)

        # Ensure num_leaves is compatible with max_depth
        max_possible_leaves = 2 ** params["max_depth"]
        if params["num_leaves"] > max_possible_leaves:
            params["num_leaves"] = max_possible_leaves

        # Add fixed params
        params.update({
            "n_estimators": 500,
            "class_weight": "balanced",
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
            "stop_words": "english",
        })

        # Cross-validate
        unique, counts = np.unique(y, return_counts=True)
        min_count = counts.min() if len(counts) > 0 else 0
        actual_splits = min(n_splits, min_count) if min_count >= 2 else 2

        skf = StratifiedKFold(
            n_splits=actual_splits, shuffle=True, random_state=42,
        )

        auc_scores = []
        for train_idx, test_idx in skf.split(rows, y):
            train_rows = [rows[i] for i in train_idx]
            train_labels = [labels[i] for i in train_idx]
            test_rows = [rows[i] for i in test_idx]

            try:
                model = CompatibilityModel(params=params)
                model.fit(train_rows, train_labels)
                proba = model.predict_proba(test_rows)
                pred = (proba >= 0.5).astype(int)
                metrics = compute_classification_metrics(
                    y[test_idx], pred, proba,
                )
                auc = metrics.get("roc_auc")
                if auc is not None:
                    auc_scores.append(auc)
            except Exception as e:
                # If a configuration fails, return a bad score
                return 0.0

        if not auc_scores:
            return 0.0
        return float(np.mean(auc_scores))

    return objective


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Bayesian hyperparameter optimization with Optuna",
    )
    ap.add_argument("--csv", help="Path to labeled CSV file")
    ap.add_argument(
        "--n-trials", type=int, default=50,
        help="Number of Optuna trials (default: 50)",
    )
    ap.add_argument(
        "--n-splits", type=int, default=5,
        help="Number of CV folds (default: 5)",
    )
    args = ap.parse_args()

    print("=" * 60)
    print("  HYPERPARAMETER OPTIMIZATION (Optuna)")
    print("=" * 60)

    # Load data
    print("\n[DATA] Loading data...")
    rows, labels = _load_data(args.csv)
    y = np.array(labels)
    unique, counts = np.unique(y, return_counts=True)
    print(f"  Samples: {len(rows)}")
    for cls, cnt in zip(unique, counts):
        print(f"  Class {cls}: {cnt}")

    # Create and run study
    print(f"\n[OPTUNA] Running {args.n_trials} trials "
          f"({args.n_splits}-fold CV, objective=ROC-AUC)...")
    start = time.time()

    study = optuna.create_study(
        direction="maximize",
        study_name="compatibility_model_optimization",
    )
    objective = create_objective(rows, labels, n_splits=args.n_splits)
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    duration = time.time() - start
    print(f"\n  Optimization completed in {duration:.1f}s")
    print(f"  Best ROC-AUC: {study.best_value:.4f}")

    # Prepare best params for saving
    best_params = dict(study.best_params)

    # Convert ngram_range string to list for JSON
    ngram_str = best_params.pop("ngram_range", "(1, 2)")
    if ngram_str == "(1, 1)":
        best_params["ngram_range"] = [1, 1]
    else:
        best_params["ngram_range"] = [1, 2]

    # Add fixed params
    best_params.update({
        "n_estimators": 500,
        "class_weight": "balanced",
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
        "stop_words": "english",
    })

    # Ensure num_leaves compatibility
    max_possible = 2 ** best_params.get("max_depth", 6)
    if best_params.get("num_leaves", 50) > max_possible:
        best_params["num_leaves"] = max_possible

    # Save best parameters
    output_path = Path(settings.best_params_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    print(f"\n[SAVE] Best parameters saved to {output_path}")

    print(f"\n  Best parameters:")
    for k, v in sorted(best_params.items()):
        print(f"    {k}: {v}")

    print(f"\n  Next step: retrain with optimized params:")
    print(f"    python training/train.py"
          + (f" --csv {args.csv}" if args.csv else ""))
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
