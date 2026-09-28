"""Compatibility model: LightGBM + TF-IDF/SVD + probability calibration.

Replaces the baseline Logistic Regression with a gradient boosting
ensemble over 13 engineered numeric features and 150 SVD components
derived from TF-IDF.  Output probabilities are calibrated with isotonic
regression so that the compatibility score is a well-calibrated
probability estimate.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import hstack as sparse_hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from app.config import settings
from app.ml.features import (
    NUMERIC_FEATURE_NAMES,
    extract_numeric_features,
    extract_text_pair,
)
from app.ml.metrics import (
    compute_classification_metrics,
    compute_ranking_metrics,
    find_optimal_threshold,
)

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None  # type: ignore[assignment,misc]


def _load_best_params() -> dict[str, Any]:
    """Load hyperparameters from Optuna results, if available."""
    path = Path(settings.best_params_path)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


# ──────────────────────────────────────────────────────────────────────
# Default hyperparameters (overridden by best_params.json when present)
# ──────────────────────────────────────────────────────────────────────

_DEFAULT_TFIDF_PARAMS: dict[str, Any] = {
    "ngram_range": (1, 2),
    "min_df": 1,
    "max_df": 1.0,
    "max_features": 30_000,
    "stop_words": "english",
}

_DEFAULT_SVD_PARAMS: dict[str, Any] = {
    "n_components": 150,
    "random_state": 42,
}

_DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 50,
    "min_child_samples": 10,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1,
}


class CompatibilityModel:
    """Resume/job compatibility scorer.

    Architecture
    ------------
    1. TF-IDF vectorization of concatenated resume + job text.
    2. TruncatedSVD (LSA) to reduce TF-IDF to dense components.
    3. 13 hand-engineered numeric features (see ``features.py``).
    4. Cosine similarity between resume and job TF-IDF vectors.
    5. Feature matrix = SVD components ‖ numeric features.
    6. LightGBM gradient boosted classifier.
    7. Isotonic calibration of output probabilities.
    """

    def __init__(self, params: dict[str, Any] | None = None):
        best = _load_best_params()
        p = {**best, **(params or {})}

        # TF-IDF
        tfidf_kw = {
            k: p.get(k, _DEFAULT_TFIDF_PARAMS[k]) for k in _DEFAULT_TFIDF_PARAMS
        }
        # ngram_range may be stored as a list in JSON; convert to tuple
        nr = tfidf_kw["ngram_range"]
        if isinstance(nr, list):
            tfidf_kw["ngram_range"] = tuple(nr)
        self.vectorizer = TfidfVectorizer(**tfidf_kw)

        # SVD
        svd_kw = {
            k: p.get(k, _DEFAULT_SVD_PARAMS[k]) for k in _DEFAULT_SVD_PARAMS
        }
        self.svd = TruncatedSVD(**svd_kw)

        # Scaler for numeric features
        self.scaler = StandardScaler()

        # Classifier
        if LGBMClassifier is not None:
            lgbm_kw = {
                k: p.get(k, _DEFAULT_LGBM_PARAMS[k]) for k in _DEFAULT_LGBM_PARAMS
            }
            self.clf = LGBMClassifier(**lgbm_kw)
        else:
            # Fallback if lightgbm is not installed
            self.clf = LogisticRegression(
                max_iter=1200, class_weight="balanced", random_state=42,
            )

        self.calibrated_clf: CalibratedClassifierCV | None = None
        self.optimal_threshold: float = 0.5
        self.feature_importance_: dict[str, float] = {}
        self.trained = False

    # ── helpers ────────────────────────────────────────────────────────

    def _build_feature_matrix(
        self, rows: list[dict[str, Any]], *, fit: bool = False,
    ) -> np.ndarray:
        """Build the combined feature matrix from *rows*.

        When ``fit=True`` the vectorizer, SVD, and scaler are fitted.
        """
        texts = [extract_text_pair(r["resume"], r["job"]) for r in rows]

        # TF-IDF
        if fit:
            X_tfidf = self.vectorizer.fit_transform(texts)
        else:
            X_tfidf = self.vectorizer.transform(texts)

        # Per-pair cosine similarity (resume vs. job through TF-IDF)
        resume_texts = [
            r["resume"].get("raw_text", "") + " " + " ".join(r["resume"].get("skills", []))
            for r in rows
        ]
        job_texts = [
            r["job"].get("title", "") + " " + r["job"].get("description", "")
            + " " + " ".join(r["job"].get("skills", []))
            for r in rows
        ]
        if fit:
            # Use the already-fitted vectorizer
            R = self.vectorizer.transform(resume_texts)
            J = self.vectorizer.transform(job_texts)
        else:
            R = self.vectorizer.transform(resume_texts)
            J = self.vectorizer.transform(job_texts)

        cos_sims = np.array([
            float(cosine_similarity(R[i:i+1], J[i:i+1])[0, 0])
            for i in range(len(rows))
        ])

        # SVD (dimensionality reduction)
        if fit:
            n_components = min(self.svd.n_components, X_tfidf.shape[1])
            if n_components != self.svd.n_components:
                self.svd = TruncatedSVD(
                    n_components=n_components, random_state=42,
                )
            X_svd = self.svd.fit_transform(X_tfidf)
        else:
            X_svd = self.svd.transform(X_tfidf)

        # Numeric features (with cosine sim injected)
        X_num = np.vstack([
            extract_numeric_features(
                r["resume"], r["job"], r.get("market"), cosine_sim=cos_sims[i],
            )
            for i, r in enumerate(rows)
        ])

        if fit:
            X_num = self.scaler.fit_transform(X_num)
        else:
            X_num = self.scaler.transform(X_num)

        return np.hstack([X_svd, X_num])

    def _extract_feature_importance(self) -> dict[str, float]:
        """Extract feature importance from the trained classifier."""
        try:
            if hasattr(self.clf, "feature_importances_"):
                importances = self.clf.feature_importances_
            elif hasattr(self.clf, "coef_"):
                importances = np.abs(self.clf.coef_[0])
            else:
                return {}
        except Exception:
            return {}

        n_svd = self.svd.n_components if hasattr(self.svd, "n_components") else 0
        names = [f"svd_{i}" for i in range(n_svd)] + list(NUMERIC_FEATURE_NAMES)

        if len(names) != len(importances):
            # Mismatch — return raw indexed importances
            return {f"feature_{i}": float(v) for i, v in enumerate(importances)}

        ranked = sorted(
            zip(names, importances), key=lambda x: x[1], reverse=True,
        )
        return {name: float(val) for name, val in ranked}

    # ── training ──────────────────────────────────────────────────────

    def fit(self, rows: list[dict], labels: list[int]) -> None:
        """Fit the full pipeline on the provided data."""
        X = self._build_feature_matrix(rows, fit=True)
        y = np.array(labels)
        self.clf.fit(X, y)
        self.feature_importance_ = self._extract_feature_importance()
        self.trained = True

    def fit_calibrated(
        self, rows: list[dict], labels: list[int], cv: int = 3,
    ) -> None:
        """Fit with isotonic probability calibration (cross-validated).

        This fits the base classifier *and* wraps it in a calibrated
        classifier for better probability estimates.
        """
        X = self._build_feature_matrix(rows, fit=True)
        y = np.array(labels)

        # Need enough samples per class for CV calibration
        unique, counts = np.unique(y, return_counts=True)
        min_count = counts.min() if len(counts) > 0 else 0
        actual_cv = min(cv, min_count) if min_count >= 2 else 2

        if min_count < 2:
            # Fall back to uncalibrated fit
            self.clf.fit(X, y)
            self.calibrated_clf = None
        else:
            self.clf.fit(X, y)
            self.calibrated_clf = CalibratedClassifierCV(
                self.clf, method="isotonic", cv=actual_cv,
            )
            self.calibrated_clf.fit(X, y)

        self.feature_importance_ = self._extract_feature_importance()
        self.trained = True

    # ── validation ────────────────────────────────────────────────────

    def validate(
        self,
        rows: list[dict],
        labels: list[int],
        n_splits: int = 5,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Run stratified k-fold cross-validation and return aggregated metrics.

        After CV, trains a final model on ALL data.
        """
        y = np.array(labels)

        # Adjust n_splits to available data
        unique, counts = np.unique(y, return_counts=True)
        min_count = counts.min() if len(counts) > 0 else 0
        actual_splits = min(n_splits, min_count) if min_count >= 2 else 2

        skf = StratifiedKFold(
            n_splits=actual_splits, shuffle=True, random_state=random_state,
        )

        fold_metrics_list: list[dict[str, Any]] = []
        all_proba = np.zeros(len(y))
        all_pred = np.zeros(len(y), dtype=int)

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(rows, y)):
            train_rows = [rows[i] for i in train_idx]
            train_labels = [labels[i] for i in train_idx]
            test_rows = [rows[i] for i in test_idx]

            self.fit(train_rows, train_labels)
            proba = self.predict_proba(test_rows)
            pred = (proba >= 0.5).astype(int)

            fold_m = compute_classification_metrics(y[test_idx], pred, proba)
            fold_m["fold"] = fold_idx
            fold_m["test_size"] = len(test_idx)
            fold_metrics_list.append(fold_m)

            all_proba[test_idx] = proba
            all_pred[test_idx] = pred

        # Aggregate across folds
        metric_keys = ["accuracy", "f1", "precision", "recall", "roc_auc", "brier_score"]
        cv_metrics: dict[str, Any] = {}
        for key in metric_keys:
            values = [fm[key] for fm in fold_metrics_list if fm.get(key) is not None]
            if values:
                cv_metrics[f"{key}_mean"] = round(float(np.mean(values)), 4)
                cv_metrics[f"{key}_std"] = round(float(np.std(values)), 4)
            else:
                cv_metrics[f"{key}_mean"] = None
                cv_metrics[f"{key}_std"] = None

        # Overall metrics from out-of-fold predictions
        overall = compute_classification_metrics(y, all_pred, all_proba)
        cv_metrics["overall"] = overall

        # Optimal threshold
        self.optimal_threshold = find_optimal_threshold(y, all_proba)
        cv_metrics["optimal_threshold"] = round(self.optimal_threshold, 4)

        cv_metrics["n_splits"] = actual_splits
        cv_metrics["total_samples"] = len(y)

        # ── Train final model on ALL data ──
        self.fit_calibrated(rows, labels)

        return {
            "cv_metrics": cv_metrics,
            "fold_metrics": fold_metrics_list,
            "feature_importance": self.feature_importance_,
        }

    # ── prediction ────────────────────────────────────────────────────

    def predict_proba(self, rows: list[dict]) -> np.ndarray:
        """Return calibrated probability estimates for each row."""
        if not self.trained:
            raise RuntimeError("Model not trained")
        X = self._build_feature_matrix(rows, fit=False)
        if self.calibrated_clf is not None:
            return self.calibrated_clf.predict_proba(X)[:, 1]
        return self.clf.predict_proba(X)[:, 1]

    # ── persistence ───────────────────────────────────────────────────

    def save(self) -> str:
        """Save the model and return the path."""
        os.makedirs(os.path.dirname(settings.model_path), exist_ok=True)
        joblib.dump(self, settings.model_path)
        return settings.model_path

    @classmethod
    def load(cls) -> "CompatibilityModel | None":
        """Load a previously saved model, or return None."""
        if os.path.exists(settings.model_path):
            try:
                return joblib.load(settings.model_path)
            except Exception:
                return None
        return None

    def get_hyperparameters(self) -> dict[str, Any]:
        """Return the current hyperparameters for experiment logging."""
        params: dict[str, Any] = {}
        # TF-IDF params
        for key in _DEFAULT_TFIDF_PARAMS:
            val = getattr(self.vectorizer, key, _DEFAULT_TFIDF_PARAMS[key])
            if isinstance(val, tuple):
                val = list(val)
            params[key] = val
        # SVD params
        params["svd_n_components"] = getattr(
            self.svd, "n_components", _DEFAULT_SVD_PARAMS["n_components"],
        )
        # Classifier params
        if hasattr(self.clf, "get_params"):
            clf_params = self.clf.get_params()
            for key in _DEFAULT_LGBM_PARAMS:
                if key in clf_params:
                    params[key] = clf_params[key]
        return params


# ── Module-level singleton ────────────────────────────────────────────

model = CompatibilityModel.load()
