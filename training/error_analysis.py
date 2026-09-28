"""Post-training error analysis with SHAP and subpopulation slicing.

Trains the model on bootstrap or CSV data, then analyses:
- Global feature importance via SHAP
- Worst false positives and false negatives
- Subpopulation metrics sliced by job category, experience level, skill count

Usage
-----
::

    python training/error_analysis.py
    python training/error_analysis.py --csv data/matches.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from app.config import settings
from app.ml.model import CompatibilityModel
from app.ml.features import NUMERIC_FEATURE_NAMES
from app.ml.metrics import compute_classification_metrics


def _load_data(csv_path: str | None):
    """Load training data."""
    from training.train import bootstrap, from_csv
    if csv_path:
        return from_csv(csv_path)
    return bootstrap()


def _shap_importance(model: CompatibilityModel, X: np.ndarray) -> dict[str, float]:
    """Compute SHAP-based global feature importance.

    Falls back to the model's built-in feature importance if SHAP fails.
    """
    try:
        import shap
    except ImportError:
        print("  [SHAP] shap not installed — using built-in importance")
        return model.feature_importance_

    n_svd = model.svd.n_components if hasattr(model.svd, "n_components") else 0
    feature_names = [f"svd_{i}" for i in range(n_svd)] + list(NUMERIC_FEATURE_NAMES)

    try:
        # Use a subsample for speed
        sample_size = min(200, X.shape[0])
        idx = np.random.RandomState(42).choice(X.shape[0], sample_size, replace=False)
        X_sample = X[idx]

        # Try TreeExplainer for tree-based models, else KernelExplainer
        if hasattr(model.clf, "predict_proba") and hasattr(model.clf, "booster_"):
            explainer = shap.TreeExplainer(model.clf)
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # positive class
        else:
            explainer = shap.Explainer(model.clf, X_sample)
            shap_values = explainer(X_sample).values
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]

        # Mean absolute SHAP values
        mean_abs = np.mean(np.abs(shap_values), axis=0)

        if len(feature_names) == len(mean_abs):
            importance = dict(zip(feature_names, mean_abs.tolist()))
        else:
            importance = {f"feature_{i}": float(v) for i, v in enumerate(mean_abs)}

        # Sort by importance
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
        return importance

    except Exception as e:
        print(f"  [SHAP] SHAP computation failed ({e}) — using built-in importance")
        return model.feature_importance_


def _analyse_misclassifications(
    rows: list[dict],
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    top_n: int = 10,
) -> dict[str, list[dict]]:
    """Identify worst false positives and false negatives."""
    y_pred = (y_proba >= threshold).astype(int)

    false_positives = []
    false_negatives = []

    for i in range(len(y_true)):
        entry = {
            "index": int(i),
            "job_title": rows[i]["job"].get("title", ""),
            "true_label": int(y_true[i]),
            "predicted_proba": round(float(y_proba[i]), 4),
            "resume_skills": rows[i]["resume"].get("skills", [])[:10],
            "job_skills": rows[i]["job"].get("skills", [])[:10],
            "experience_years": rows[i]["resume"].get("experience_years", 0),
        }
        if y_true[i] == 0 and y_pred[i] == 1:
            entry["confidence_error"] = round(float(y_proba[i] - threshold), 4)
            false_positives.append(entry)
        elif y_true[i] == 1 and y_pred[i] == 0:
            entry["confidence_error"] = round(float(threshold - y_proba[i]), 4)
            false_negatives.append(entry)

    # Sort by confidence of error (worst first)
    false_positives.sort(key=lambda x: x["confidence_error"], reverse=True)
    false_negatives.sort(key=lambda x: x["confidence_error"], reverse=True)

    return {
        "false_positives": false_positives[:top_n],
        "false_negatives": false_negatives[:top_n],
        "total_false_positives": len(false_positives),
        "total_false_negatives": len(false_negatives),
    }


def _subpopulation_analysis(
    rows: list[dict],
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Slice metrics by job category, experience level, and skill count."""
    y_pred = (y_proba >= threshold).astype(int)
    results: dict[str, dict] = {}

    # --- By job title ---
    title_groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        title = row["job"].get("title", "Unknown")
        title_groups.setdefault(title, []).append(i)

    by_title: dict[str, Any] = {}
    for title, indices in sorted(title_groups.items()):
        idx = np.array(indices)
        if len(idx) < 2 or len(set(y_true[idx])) < 2:
            by_title[title] = {"n": len(idx), "note": "insufficient data"}
            continue
        m = compute_classification_metrics(y_true[idx], y_pred[idx], y_proba[idx])
        m["n"] = len(idx)
        by_title[title] = {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
    results["by_job_title"] = by_title

    # --- By experience bracket ---
    exp_brackets = {"0-2yr": (0, 2), "3-5yr": (3, 5), "6+yr": (6, 100)}
    by_exp: dict[str, Any] = {}
    for bracket_name, (lo, hi) in exp_brackets.items():
        indices = [
            i for i, row in enumerate(rows)
            if lo <= float(row["resume"].get("experience_years", 0) or 0) <= hi
        ]
        if len(indices) < 2:
            by_exp[bracket_name] = {"n": len(indices), "note": "insufficient data"}
            continue
        idx = np.array(indices)
        if len(set(y_true[idx])) < 2:
            by_exp[bracket_name] = {"n": len(idx), "note": "single class only"}
            continue
        m = compute_classification_metrics(y_true[idx], y_pred[idx], y_proba[idx])
        m["n"] = len(idx)
        by_exp[bracket_name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
    results["by_experience_bracket"] = by_exp

    # --- By skill count ---
    skill_brackets = {"0-3": (0, 3), "4-6": (4, 6), "7+": (7, 100)}
    by_skills: dict[str, Any] = {}
    for bracket_name, (lo, hi) in skill_brackets.items():
        indices = [
            i for i, row in enumerate(rows)
            if lo <= len(row["resume"].get("skills", [])) <= hi
        ]
        if len(indices) < 2:
            by_skills[bracket_name] = {"n": len(indices), "note": "insufficient data"}
            continue
        idx = np.array(indices)
        if len(set(y_true[idx])) < 2:
            by_skills[bracket_name] = {"n": len(idx), "note": "single class only"}
            continue
        m = compute_classification_metrics(y_true[idx], y_pred[idx], y_proba[idx])
        m["n"] = len(idx)
        by_skills[bracket_name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
    results["by_skill_count_bracket"] = by_skills

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-training error analysis")
    ap.add_argument("--csv", help="Path to labeled CSV file")
    ap.add_argument(
        "--output", default="models/error_analysis.json",
        help="Output path (default: models/error_analysis.json)",
    )
    args = ap.parse_args()

    print("=" * 60)
    print("  ERROR ANALYSIS & FEATURE IMPORTANCE")
    print("=" * 60)

    # Load data
    print("\n[DATA] Loading data...")
    rows, labels = _load_data(args.csv)
    y = np.array(labels)
    print(f"  Samples: {len(rows)}")

    # Train/test split for analysis
    idx = np.arange(len(rows))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.25, random_state=42, stratify=y,
    )

    train_rows = [rows[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    test_rows = [rows[i] for i in test_idx]

    # Train model
    print("\n[TRAIN] Training model for analysis...")
    model = CompatibilityModel()
    model.fit(train_rows, train_labels)

    # Predictions on test set
    y_test = y[test_idx]
    proba = model.predict_proba(test_rows)
    threshold = model.optimal_threshold

    # SHAP feature importance
    print("\n[SHAP] Computing feature importance...")
    X_test = model._build_feature_matrix(test_rows, fit=False)
    shap_importance = _shap_importance(model, X_test)
    print("  Top 10 features:")
    for i, (name, val) in enumerate(list(shap_importance.items())[:10]):
        print(f"    {i + 1:>2}. {name:<25} {val:.4f}")

    # Misclassification analysis
    print("\n[ERRORS] Analysing misclassifications...")
    misclass = _analyse_misclassifications(
        test_rows, y_test, proba, threshold=threshold,
    )
    print(f"  False positives: {misclass['total_false_positives']}")
    print(f"  False negatives: {misclass['total_false_negatives']}")

    # Subpopulation analysis
    print("\n[SUBPOP] Slicing metrics by subpopulation...")
    subpop = _subpopulation_analysis(test_rows, y_test, proba, threshold=threshold)

    for group_name, group_data in subpop.items():
        print(f"\n  {group_name}:")
        for subgroup, metrics in group_data.items():
            n = metrics.get("n", 0)
            f1 = metrics.get("f1", "N/A")
            auc = metrics.get("roc_auc", "N/A")
            if isinstance(f1, float):
                f1 = f"{f1:.3f}"
            if isinstance(auc, float):
                auc = f"{auc:.3f}"
            print(f"    {subgroup:<25} n={n:<5} F1={f1:<8} AUC={auc}")

    # Save results
    report = {
        "threshold_used": threshold,
        "test_set_size": len(test_idx),
        "shap_feature_importance": shap_importance,
        "misclassifications": misclass,
        "subpopulation_analysis": subpop,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVE] Report saved to {output_path}")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
