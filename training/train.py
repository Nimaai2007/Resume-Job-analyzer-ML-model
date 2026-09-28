"""Training pipeline with hard-negative mining, SMOTE, 5-fold CV,
early stopping, and experiment logging.

Usage
-----
Bootstrap (synthetic data)::

    python training/train.py

Train on labeled CSV::

    python training/train.py --csv data/matches.csv

Skip SMOTE::

    python training/train.py --no-smote
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.ml.model import CompatibilityModel
from app.ml.experiment_tracker import ExperimentTracker, data_hash
from app.nlp.parser import extract_skills, parse_resume

# ---------------------------------------------------------------------------
# Role definitions for synthetic data generation
# ---------------------------------------------------------------------------

ROLES = [
    ("Data Scientist", "python sql machine learning statistics pandas numpy scikit-learn"),
    ("Machine Learning Engineer", "python pytorch tensorflow docker kubernetes machine learning deep learning"),
    ("Data Analyst", "python sql excel power bi statistics data analysis tableau"),
    ("Software Engineer", "python java javascript git docker sql postgresql"),
    ("DevOps Engineer", "linux docker kubernetes aws terraform git"),
    ("Cloud Engineer", "aws azure docker kubernetes terraform linux gcp"),
    ("Backend Engineer", "python java sql postgresql docker fastapi django"),
    ("Frontend Engineer", "javascript typescript react next.js git"),
    ("AI Engineer", "python pytorch tensorflow machine learning deep learning nlp computer vision"),
    ("Cybersecurity Analyst", "linux python sql communication problem solving"),
]

# Pairs of (source_role_idx, target_role_idx) for hard negatives — roles that
# share significant skill overlap but are meaningfully different.
_HARD_NEGATIVE_PAIRS = [
    (0, 2),   # Data Scientist ↔ Data Analyst
    (0, 1),   # Data Scientist ↔ ML Engineer
    (1, 8),   # ML Engineer ↔ AI Engineer
    (3, 6),   # Software Engineer ↔ Backend Engineer
    (4, 5),   # DevOps Engineer ↔ Cloud Engineer
    (2, 9),   # Data Analyst ↔ Cybersecurity Analyst
    (6, 7),   # Backend Engineer ↔ Frontend Engineer
]

# Lightweight synonym map for text augmentation during bootstrap
_SYNONYMS = {
    "python": ["python3", "py"],
    "machine learning": ["ML", "machine-learning"],
    "deep learning": ["DL", "deep-learning"],
    "statistics": ["statistical analysis", "stats"],
    "docker": ["containerization", "docker containers"],
    "kubernetes": ["k8s", "container orchestration"],
    "aws": ["amazon web services", "AWS cloud"],
    "communication": ["interpersonal skills", "team communication"],
}


def _augment_text(text: str) -> str:
    """Apply lightweight synonym replacement to augment training text."""
    result = text
    for original, synonyms in _SYNONYMS.items():
        if original in result.lower() and random.random() < 0.3:
            replacement = random.choice(synonyms)
            result = re.sub(
                re.escape(original), replacement, result, count=1, flags=re.IGNORECASE,
            )
    # Random skill reordering: split on commas, shuffle, rejoin
    if "," in result and random.random() < 0.4:
        parts = result.split(",")
        random.shuffle(parts)
        result = ",".join(parts)
    return result


def bootstrap() -> tuple[list[dict], list[int]]:
    """Generate synthetic training data with hard negative mining.

    Produces three categories of examples:
    1. **Positive matches**: Candidates with most required skills applied to
       the correct role.
    2. **Easy negatives**: Candidates with few relevant skills applied to a
       random role.
    3. **Hard negatives**: Candidates applied to a *similar but wrong* role
       (e.g., Data Analyst resume scored against ML Engineer).
    """
    rows: list[dict] = []
    labels: list[int] = []

    for role, skills_str in ROLES:
        skill_list = skills_str.split()

        for _ in range(40):
            # --- Positive match ---
            good = True
            n_skills = max(len(skill_list) - 1, len(skill_list) * 3 // 4)
            chosen = random.sample(skill_list, min(n_skills, len(skill_list)))
            exp_years = random.randint(3, 8)
            resume_text = _augment_text(
                f"Professional with {', '.join(chosen)} and {exp_years} years "
                f"experience. Projects and experience in {role}."
            )
            resume = parse_resume(resume_text)
            job = {
                "title": role,
                "description": skills_str,
                "skills": skill_list,
                "experience_required": 3,
            }
            rows.append({
                "resume": resume, "job": job,
                "market": {"demand": round(random.uniform(0.3, 0.9), 2),
                           "momentum": round(random.uniform(-0.2, 0.3), 2)},
            })
            labels.append(1)

            # --- Easy negative ---
            n_easy = max(1, len(skill_list) // 3)
            chosen_neg = random.sample(skill_list, n_easy)
            exp_neg = random.randint(0, 2)
            resume_text_neg = _augment_text(
                f"Professional with {', '.join(chosen_neg)} and {exp_neg} years "
                f"experience."
            )
            resume_neg = parse_resume(resume_text_neg)
            rows.append({
                "resume": resume_neg, "job": job,
                "market": {"demand": round(random.uniform(0.3, 0.9), 2),
                           "momentum": round(random.uniform(-0.2, 0.3), 2)},
            })
            labels.append(0)

    # --- Hard negatives ---
    for src_idx, tgt_idx in _HARD_NEGATIVE_PAIRS:
        src_role, src_skills_str = ROLES[src_idx]
        tgt_role, tgt_skills_str = ROLES[tgt_idx]
        tgt_skills = tgt_skills_str.split()

        for _ in range(25):
            # Resume for the source role, job listing for the target role
            src_skills = src_skills_str.split()
            n_src = max(len(src_skills) - 1, len(src_skills) * 3 // 4)
            chosen = random.sample(src_skills, min(n_src, len(src_skills)))
            exp = random.randint(2, 6)
            resume_text = _augment_text(
                f"Professional with {', '.join(chosen)} and {exp} years "
                f"experience. Projects and experience in {src_role}."
            )
            resume = parse_resume(resume_text)
            job = {
                "title": tgt_role,
                "description": tgt_skills_str,
                "skills": tgt_skills,
                "experience_required": 3,
            }
            rows.append({
                "resume": resume, "job": job,
                "market": {"demand": round(random.uniform(0.3, 0.9), 2),
                           "momentum": round(random.uniform(-0.2, 0.3), 2)},
            })
            labels.append(0)

    return rows, labels


def from_csv(path: str) -> tuple[list[dict], list[int]]:
    """Load training data from a labeled CSV file."""
    rows: list[dict] = []
    labels: list[int] = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            resume = parse_resume(r.get("resume_text", ""))
            job = {
                "title": r.get("job_title", ""),
                "description": r.get("job_description", ""),
                "skills": extract_skills(r.get("job_description", "")),
                "experience_required": float(r.get("experience_required") or 0),
            }
            demand = float(r.get("demand") or 0)
            momentum = float(r.get("momentum") or 0)
            rows.append({
                "resume": resume, "job": job,
                "market": {"demand": demand, "momentum": momentum},
            })
            labels.append(int(float(r["label"])))
    return rows, labels


def apply_smote(
    rows: list[dict], labels: list[int], model: CompatibilityModel,
) -> tuple[list[dict], list[int]]:
    """Apply SMOTE oversampling to the minority class via the feature matrix.

    Because SMOTE operates on numeric arrays, we build the feature matrix
    first, apply SMOTE, then create synthetic row dicts that wrap the
    oversampled features.  The model's vectorizer/scaler must already be
    fitted.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        print("  [SMOTE] imbalanced-learn not installed — skipping SMOTE")
        return rows, labels

    y = np.array(labels)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2:
        return rows, labels

    ratio = counts.min() / counts.max()
    if ratio >= 0.6:
        print(f"  [SMOTE] Class ratio {ratio:.2f} — balanced enough, skipping")
        return rows, labels

    # Build feature matrix from the already-fitted model
    X = model._build_feature_matrix(rows, fit=True)

    min_samples = counts.min()
    k_neighbors = min(5, min_samples - 1) if min_samples > 1 else 1
    if k_neighbors < 1:
        return rows, labels

    smote = SMOTE(k_neighbors=k_neighbors, random_state=42)
    X_res, y_res = smote.fit_resample(X, y)

    # The original rows are kept as-is; synthetic rows get placeholder dicts
    n_original = len(rows)
    n_synthetic = len(y_res) - n_original
    new_rows = list(rows)
    new_labels = list(y_res[:n_original])

    # For synthetic samples, create minimal placeholder rows
    for i in range(n_synthetic):
        # Clone a random row from the minority class
        minority_class = unique[np.argmin(counts)]
        donor_idx = random.choice(
            [j for j, lab in enumerate(labels) if lab == minority_class]
        )
        new_rows.append(dict(rows[donor_idx]))
        new_labels.append(int(y_res[n_original + i]))

    print(f"  [SMOTE] {n_original} → {len(new_rows)} samples "
          f"({n_synthetic} synthetic)")
    return new_rows, new_labels


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the compatibility model")
    ap.add_argument("--csv", help="Path to labeled CSV file")
    ap.add_argument(
        "--no-smote", action="store_true",
        help="Disable SMOTE oversampling",
    )
    ap.add_argument(
        "--n-splits", type=int, default=5,
        help="Number of cross-validation folds (default: 5)",
    )
    args = ap.parse_args()

    print("=" * 60)
    print("  COMPATIBILITY MODEL TRAINING PIPELINE v2.0")
    print("=" * 60)

    # ── Load data ─────────────────────────────────────────────────
    if args.csv:
        print(f"\n[DATA] Loading from {args.csv}")
        rows, labels = from_csv(args.csv)
    else:
        print("\n[DATA] Generating bootstrap data with hard negatives")
        rows, labels = bootstrap()

    y = np.array(labels)
    unique, counts = np.unique(y, return_counts=True)
    print(f"  Total samples: {len(rows)}")
    for cls, cnt in zip(unique, counts):
        print(f"  Class {cls}: {cnt} ({cnt / len(rows) * 100:.1f}%)")

    # ── SMOTE ─────────────────────────────────────────────────────
    if not args.no_smote:
        print("\n[SMOTE] Checking class balance...")
        model_for_smote = CompatibilityModel()
        rows, labels = apply_smote(rows, labels, model_for_smote)

    # ── Cross-validation ──────────────────────────────────────────
    print(f"\n[CV] Running {args.n_splits}-fold Stratified Cross-Validation...")
    start_time = time.time()
    model = CompatibilityModel()
    results = model.validate(rows, labels, n_splits=args.n_splits)
    duration = time.time() - start_time

    cv = results["cv_metrics"]
    print(f"\n  {'Metric':<25} {'Mean':>8}  {'± Std':>8}")
    print("  " + "-" * 43)
    for key in ["accuracy", "f1", "precision", "recall", "roc_auc", "brier_score"]:
        mean_val = cv.get(f"{key}_mean")
        std_val = cv.get(f"{key}_std")
        if mean_val is not None:
            std_str = f"± {std_val:.4f}" if std_val is not None else ""
            print(f"  {key:<25} {mean_val:>8.4f}  {std_str:>8}")

    print(f"\n  Optimal threshold: {cv.get('optimal_threshold', 0.5):.4f}")
    print(f"  Training duration: {duration:.1f}s")

    # ── Feature importance ────────────────────────────────────────
    importance = results.get("feature_importance", {})
    if importance:
        print(f"\n[FEATURES] Top 10 feature importances:")
        for i, (name, val) in enumerate(list(importance.items())[:10]):
            print(f"  {i + 1:>2}. {name:<25} {val:.4f}")

    # ── Save model ────────────────────────────────────────────────
    path = model.save()
    print(f"\n[SAVE] Model saved to {path}")

    # ── Log experiment ────────────────────────────────────────────
    tracker = ExperimentTracker()
    run_path = tracker.log_run(
        hyperparameters=model.get_hyperparameters(),
        cv_metrics=cv,
        fold_metrics=results.get("fold_metrics", []),
        data_hash_value=data_hash(rows, labels),
        training_rows=len(rows),
        training_duration_seconds=duration,
        feature_importance=importance,
        optimal_threshold=cv.get("optimal_threshold", 0.5),
        notes=f"Source: {'csv:' + args.csv if args.csv else 'bootstrap'}",
    )
    print(f"[LOG] Experiment logged to {run_path}")
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
