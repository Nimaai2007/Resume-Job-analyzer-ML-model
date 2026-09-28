"""Multi-model training pipeline: trains and compares multiple classifiers.

Trains: Logistic Regression (baseline), Random Forest, AdaBoost, XGBoost, LightGBM
Selects the best model based on validation results.

Usage:
    python training/train_models.py
    python training/train_models.py --csv data/processed/training_data.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from sklearn.model_selection import train_test_split

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.model import CompatibilityModel
from app.nlp.parser import parse_resume, extract_skills


# ── Role definitions for synthetic bootstrap ─────────────────────────

ROLES = [
    ("Data Scientist", "python sql machine learning statistics pandas numpy scikit-learn data analysis"),
    ("Machine Learning Engineer", "python pytorch tensorflow docker kubernetes machine learning deep learning aws"),
    ("Data Analyst", "python sql excel power bi statistics data analysis tableau data visualization"),
    ("Software Engineer", "python java javascript git docker sql postgresql rest api"),
    ("DevOps Engineer", "linux docker kubernetes aws terraform git ci/cd jenkins"),
    ("Cloud Engineer", "aws azure docker kubernetes terraform linux gcp python"),
    ("Backend Engineer", "python java sql postgresql docker fastapi django rest api microservices"),
    ("Frontend Engineer", "javascript typescript react next.js git html css"),
    ("AI Engineer", "python pytorch tensorflow machine learning deep learning natural language processing computer vision docker"),
    ("Business Analyst", "sql excel power bi data analysis communication project management agile"),
    ("Cybersecurity Analyst", "linux python sql cybersecurity network security communication"),
    ("Data Engineer", "python sql spark airflow aws docker data engineering etl postgresql"),
]

_HARD_NEGATIVES = [
    (0, 2), (0, 1), (1, 8), (3, 6), (4, 5), (2, 9), (6, 7),
]


def bootstrap_data() -> tuple[list[dict], list[int]]:
    """Generate synthetic training data with hard negatives."""
    rows, labels = [], []

    for role, skills_str in ROLES:
        skill_list = skills_str.split()
        for _ in range(40):
            # Positive match
            n = max(len(skill_list) - 1, len(skill_list) * 3 // 4)
            chosen = random.sample(skill_list, min(n, len(skill_list)))
            exp = random.randint(3, 8)
            text = f"Professional with {', '.join(chosen)} and {exp} years experience in {role}."
            resume = parse_resume(text)
            job = {"title": role, "description": skills_str, "skills": skill_list, "experience_required": 3}
            rows.append({"resume": resume, "job": job, "market": {"demand": 0.5, "momentum": 0.0}})
            labels.append(1)

            # Easy negative
            n_neg = max(1, len(skill_list) // 3)
            chosen_neg = random.sample(skill_list, n_neg)
            exp_neg = random.randint(0, 2)
            text_neg = f"Professional with {', '.join(chosen_neg)} and {exp_neg} years experience."
            resume_neg = parse_resume(text_neg)
            rows.append({"resume": resume_neg, "job": job, "market": {"demand": 0.5, "momentum": 0.0}})
            labels.append(0)

    # Hard negatives
    for src_idx, tgt_idx in _HARD_NEGATIVES:
        src_role, src_skills = ROLES[src_idx]
        tgt_role, tgt_skills = ROLES[tgt_idx]
        for _ in range(25):
            src_list = src_skills.split()
            n = max(len(src_list) - 1, len(src_list) * 3 // 4)
            chosen = random.sample(src_list, min(n, len(src_list)))
            exp = random.randint(2, 6)
            text = f"Professional with {', '.join(chosen)} and {exp} years experience in {src_role}."
            resume = parse_resume(text)
            job = {"title": tgt_role, "description": tgt_skills, "skills": tgt_skills.split(), "experience_required": 3}
            rows.append({"resume": resume, "job": job, "market": {"demand": 0.5, "momentum": 0.0}})
            labels.append(0)

    return rows, labels


def from_csv(path: str) -> tuple[list[dict], list[int]]:
    """Load training data from CSV."""
    rows, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            resume = parse_resume(r.get("resume_text", ""))
            job = {
                "title": r.get("job_title", ""),
                "description": r.get("job_description", ""),
                "skills": extract_skills(r.get("job_description", "")),
                "experience_required": float(r.get("experience_required") or 0),
            }
            rows.append({"resume": resume, "job": job, "market": {"demand": 0.5, "momentum": 0.0}})
            labels.append(int(float(r["label"])))
    return rows, labels


def train_and_evaluate_lightgbm(rows, labels, train_idx, val_idx, test_idx):
    """Train LightGBM using the CompatibilityModel wrapper."""
    train_rows = [rows[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]
    test_rows = [rows[i] for i in test_idx]

    model = CompatibilityModel()
    start = time.time()
    model.fit(train_rows, train_labels)
    train_time = time.time() - start

    # Validation predictions
    start = time.time()
    val_proba = model.predict_proba(val_rows)
    val_time = time.time() - start

    test_proba = model.predict_proba(test_rows)

    return model, val_proba, test_proba, train_time, val_time


def evaluate_predictions(y_true, y_proba, threshold=0.5):
    """Compute metrics from predictions."""
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(set(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = None
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Multi-model training pipeline")
    ap.add_argument("--csv", help="Path to labeled CSV file")
    ap.add_argument("--test-size", type=float, default=0.15, help="Test split ratio")
    ap.add_argument("--val-size", type=float, default=0.15, help="Validation split ratio")
    args = ap.parse_args()

    print("=" * 60)
    print("  MULTI-MODEL TRAINING PIPELINE v2.0")
    print("=" * 60)

    # Load data
    if args.csv:
        print(f"\n[DATA] Loading from {args.csv}")
        rows, labels = from_csv(args.csv)
    else:
        print("\n[DATA] Generating bootstrap data")
        rows, labels = bootstrap_data()

    y = np.array(labels)
    print(f"  Total samples: {len(rows)}")
    for cls in sorted(set(labels)):
        cnt = labels.count(cls)
        print(f"  Class {cls}: {cnt} ({cnt/len(labels)*100:.1f}%)")

    # Split: train/val/test
    idx = np.arange(len(rows))
    train_idx, test_idx = train_test_split(idx, test_size=args.test_size, random_state=42, stratify=y)
    y_train_temp = y[train_idx]
    rel_val = args.val_size / (1 - args.test_size)
    train_idx, val_idx = train_test_split(train_idx, test_size=rel_val, random_state=42, stratify=y_train_temp)

    print(f"\n  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    # ── Train LightGBM (primary) ─────────────────────────────────
    print("\n[MODEL] Training LightGBM...")
    lgbm_model, lgbm_val_proba, lgbm_test_proba, lgbm_train_time, lgbm_inf_time = \
        train_and_evaluate_lightgbm(rows, labels, train_idx, val_idx, test_idx)

    lgbm_val_metrics = evaluate_predictions(y[val_idx], lgbm_val_proba)
    lgbm_test_metrics = evaluate_predictions(y[test_idx], lgbm_test_proba)

    # Collect all results for comparison
    all_results = {
        "LightGBM": {
            "val_metrics": lgbm_val_metrics,
            "test_metrics": lgbm_test_metrics,
            "train_time": lgbm_train_time,
            "inference_time": lgbm_inf_time,
            "model_obj": lgbm_model,
        }
    }

    # ── Build feature matrix for sklearn models ──────────────────
    print("\n[FEATURES] Building feature matrix for comparison models...")
    # Use the LightGBM model's fitted vectorizer/scaler
    X_train = lgbm_model._build_feature_matrix([rows[i] for i in train_idx], fit=False)
    X_val = lgbm_model._build_feature_matrix([rows[i] for i in val_idx], fit=False)
    X_test = lgbm_model._build_feature_matrix([rows[i] for i in test_idx], fit=False)
    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    # ── Logistic Regression (baseline) ───────────────────────────
    print("[MODEL] Training Logistic Regression (baseline)...")
    lr = LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42)
    start = time.time()
    lr.fit(X_train, y_train)
    lr_train_time = time.time() - start
    start = time.time()
    lr_val_proba = lr.predict_proba(X_val)[:, 1]
    lr_inf_time = time.time() - start
    lr_test_proba = lr.predict_proba(X_test)[:, 1]
    all_results["Logistic Regression"] = {
        "val_metrics": evaluate_predictions(y_val, lr_val_proba),
        "test_metrics": evaluate_predictions(y_test, lr_test_proba),
        "train_time": lr_train_time,
        "inference_time": lr_inf_time,
    }

    # ── Random Forest ────────────────────────────────────────────
    print("[MODEL] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    start = time.time()
    rf.fit(X_train, y_train)
    rf_train_time = time.time() - start
    start = time.time()
    rf_val_proba = rf.predict_proba(X_val)[:, 1]
    rf_inf_time = time.time() - start
    rf_test_proba = rf.predict_proba(X_test)[:, 1]
    all_results["Random Forest"] = {
        "val_metrics": evaluate_predictions(y_val, rf_val_proba),
        "test_metrics": evaluate_predictions(y_test, rf_test_proba),
        "train_time": rf_train_time,
        "inference_time": rf_inf_time,
    }

    # ── AdaBoost ─────────────────────────────────────────────────
    print("[MODEL] Training AdaBoost...")
    ada = AdaBoostClassifier(n_estimators=100, random_state=42)
    start = time.time()
    ada.fit(X_train, y_train)
    ada_train_time = time.time() - start
    start = time.time()
    ada_val_proba = ada.predict_proba(X_val)[:, 1]
    ada_inf_time = time.time() - start
    ada_test_proba = ada.predict_proba(X_test)[:, 1]
    all_results["AdaBoost"] = {
        "val_metrics": evaluate_predictions(y_val, ada_val_proba),
        "test_metrics": evaluate_predictions(y_test, ada_test_proba),
        "train_time": ada_train_time,
        "inference_time": ada_inf_time,
    }

    # ── XGBoost (if available) ───────────────────────────────────
    try:
        from xgboost import XGBClassifier
        print("[MODEL] Training XGBoost...")
        xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                            random_state=42, verbosity=0, n_jobs=-1, eval_metric="logloss")
        start = time.time()
        xgb.fit(X_train, y_train)
        xgb_train_time = time.time() - start
        start = time.time()
        xgb_val_proba = xgb.predict_proba(X_val)[:, 1]
        xgb_inf_time = time.time() - start
        xgb_test_proba = xgb.predict_proba(X_test)[:, 1]
        all_results["XGBoost"] = {
            "val_metrics": evaluate_predictions(y_val, xgb_val_proba),
            "test_metrics": evaluate_predictions(y_test, xgb_test_proba),
            "train_time": xgb_train_time,
            "inference_time": xgb_inf_time,
        }
    except ImportError:
        print("[MODEL] XGBoost not installed — skipping")

    # ── Comparison Table ─────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"  {'Model':<25} {'Val F1':>8} {'Val AUC':>9} {'Test F1':>8} {'Test AUC':>9} {'Train(s)':>9}")
    print("  " + "-" * 72)
    for name, res in all_results.items():
        val_f1 = res["val_metrics"].get("f1", 0)
        val_auc = res["val_metrics"].get("roc_auc") or 0
        test_f1 = res["test_metrics"].get("f1", 0)
        test_auc = res["test_metrics"].get("roc_auc") or 0
        tt = res["train_time"]
        print(f"  {name:<25} {val_f1:>8.4f} {val_auc:>9.4f} {test_f1:>8.4f} {test_auc:>9.4f} {tt:>9.2f}")
    print("=" * 80)

    # ── Select best model by validation F1 ───────────────────────
    best_name = max(all_results, key=lambda n: all_results[n]["val_metrics"].get("f1", 0))
    best_result = all_results[best_name]
    print(f"\n[BEST] Selected model: {best_name}")
    print(f"  Validation F1: {best_result['val_metrics']['f1']:.4f}")
    print(f"  Test F1: {best_result['test_metrics']['f1']:.4f}")

    # ── Save the best model ──────────────────────────────────────
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    if best_name == "LightGBM":
        # Save the full CompatibilityModel (includes vectorizer, scaler, SVD)
        model_path = model_dir / "matcher.joblib"
        joblib.dump(lgbm_model, str(model_path))
    else:
        # For other models, save the CompatibilityModel but swap the classifier
        lgbm_model.clf = {
            "Logistic Regression": lr,
            "Random Forest": rf,
            "AdaBoost": ada,
        }.get(best_name, lgbm_model.clf)
        if best_name == "XGBoost" and "XGBoost" in all_results:
            lgbm_model.clf = xgb
        lgbm_model.calibrated_clf = None
        model_path = model_dir / "matcher.joblib"
        joblib.dump(lgbm_model, str(model_path))

    # Also keep legacy path working
    legacy_path = model_dir / "model.joblib"
    if model_path.name != "model.joblib":
        joblib.dump(lgbm_model if best_name == "LightGBM" else lgbm_model, str(legacy_path))

    print(f"[SAVE] Model saved to {model_path}")

    # ── Save metadata ────────────────────────────────────────────
    metadata = {
        "model": best_name,
        "version": "2.0",
        "features": list(range(X_train.shape[1])),
        "training_dataset": args.csv or "bootstrap",
        "train_size": len(train_idx),
        "validation_size": len(val_idx),
        "test_size": len(test_idx),
        "val_metrics": best_result["val_metrics"],
        "test_metrics": best_result["test_metrics"],
        "all_model_comparison": {
            name: {
                "val_f1": r["val_metrics"]["f1"],
                "val_auc": r["val_metrics"].get("roc_auc"),
                "test_f1": r["test_metrics"]["f1"],
                "test_auc": r["test_metrics"].get("roc_auc"),
                "train_time_s": round(r["train_time"], 2),
            }
            for name, r in all_results.items()
        },
    }

    meta_path = model_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"[SAVE] Metadata saved to {meta_path}")

    # ── Save experiment ──────────────────────────────────────────
    exp_dir = Path("experiments")
    exp_dir.mkdir(exist_ok=True)
    exp_path = exp_dir / f"experiment_{int(time.time())}"
    exp_path.mkdir(exist_ok=True)

    # Metrics JSON
    (exp_path / "metrics.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    # Classification report for best model
    if best_name == "LightGBM":
        test_proba = lgbm_test_proba
    else:
        test_proba = all_results[best_name].get("test_proba", lgbm_test_proba)
    y_test_pred = (all_results[best_name]["test_metrics"]["confusion_matrix"] is not None)
    report_text = f"Model: {best_name}\n\n"
    for name, r in all_results.items():
        report_text += f"\n{'='*40}\n{name}\n{'='*40}\n"
        for k, v in r["val_metrics"].items():
            if k != "confusion_matrix":
                report_text += f"  Val {k}: {v}\n"
        for k, v in r["test_metrics"].items():
            if k != "confusion_matrix":
                report_text += f"  Test {k}: {v}\n"

    (exp_path / "classification_report.txt").write_text(report_text, encoding="utf-8")

    # Feature importance
    if lgbm_model.feature_importance_:
        import csv as csv_mod
        with open(exp_path / "feature_importance.csv", "w", newline="", encoding="utf-8") as f:
            w = csv_mod.writer(f)
            w.writerow(["feature", "importance"])
            for name, val in lgbm_model.feature_importance_.items():
                w.writerow([name, round(val, 6)])

    print(f"[SAVE] Experiment saved to {exp_path}")
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
