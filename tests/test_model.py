"""Model training, inference, and persistence tests."""

import os
import tempfile

import numpy as np
import pytest

from app.ml.model import CompatibilityModel
from app.ml.metrics import (
    compute_classification_metrics,
    compute_ranking_metrics,
    find_optimal_threshold,
    ndcg_at_k,
    precision_at_k,
)
from app.nlp.parser import parse_resume


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bootstrap_small():
    """Create a small balanced dataset for testing."""
    rows, labels = [], []
    positives = [
        ("Python SQL machine learning statistics 5 years experience", "Data Scientist",
         "python sql machine learning statistics"),
        ("Docker Kubernetes AWS Terraform 4 years experience", "DevOps Engineer",
         "docker kubernetes aws terraform linux"),
        ("Python pandas numpy scikit-learn 3 years experience", "Data Scientist",
         "python sql machine learning statistics"),
    ]
    negatives = [
        ("JavaScript React 1 year experience", "Data Scientist",
         "python sql machine learning statistics"),
        ("Excel communication 2 years experience", "DevOps Engineer",
         "docker kubernetes aws terraform linux"),
        ("Java Spring Boot 1 year experience", "Data Scientist",
         "python sql machine learning statistics"),
    ]
    for text, title, desc in positives:
        resume = parse_resume(text)
        job = {"title": title, "description": desc,
               "skills": desc.split(), "experience_required": 3}
        rows.append({"resume": resume, "job": job,
                      "market": {"demand": 0.6, "momentum": 0.1}})
        labels.append(1)
    for text, title, desc in negatives:
        resume = parse_resume(text)
        job = {"title": title, "description": desc,
               "skills": desc.split(), "experience_required": 3}
        rows.append({"resume": resume, "job": job,
                      "market": {"demand": 0.6, "momentum": 0.1}})
        labels.append(0)
    return rows, labels


# ---------------------------------------------------------------------------
# Model training and prediction
# ---------------------------------------------------------------------------

class TestModelTraining:
    def test_fit_and_predict(self):
        rows, labels = _bootstrap_small()
        model = CompatibilityModel()
        model.fit(rows, labels)
        assert model.trained is True

        proba = model.predict_proba(rows)
        assert proba.shape == (len(rows),)
        assert np.all(proba >= 0.0)
        assert np.all(proba <= 1.0)

    def test_predict_before_training_raises(self):
        model = CompatibilityModel()
        rows, _ = _bootstrap_small()
        with pytest.raises(RuntimeError, match="not trained"):
            model.predict_proba(rows)

    def test_validate_returns_metrics(self):
        rows, labels = _bootstrap_small()
        model = CompatibilityModel()
        results = model.validate(rows, labels, n_splits=2)

        assert "cv_metrics" in results
        assert "fold_metrics" in results
        assert "feature_importance" in results

        cv = results["cv_metrics"]
        assert "accuracy_mean" in cv
        assert "f1_mean" in cv
        assert "optimal_threshold" in cv
        assert 0.0 <= cv["optimal_threshold"] <= 1.0

    def test_feature_importance_populated(self):
        rows, labels = _bootstrap_small()
        model = CompatibilityModel()
        model.fit(rows, labels)
        assert len(model.feature_importance_) > 0

    def test_calibrated_fit(self):
        rows, labels = _bootstrap_small()
        model = CompatibilityModel()
        model.fit_calibrated(rows, labels, cv=2)
        assert model.trained is True
        proba = model.predict_proba(rows)
        assert np.all(proba >= 0.0)
        assert np.all(proba <= 1.0)

    def test_get_hyperparameters(self):
        model = CompatibilityModel()
        hp = model.get_hyperparameters()
        assert "max_features" in hp
        assert "svd_n_components" in hp


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

class TestModelPersistence:
    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        model_path = str(tmp_path / "test_model.joblib")
        monkeypatch.setattr("app.config.settings.model_path", model_path)

        rows, labels = _bootstrap_small()
        model = CompatibilityModel()
        model.fit(rows, labels)
        original_proba = model.predict_proba(rows)

        model.save()
        assert os.path.exists(model_path)

        loaded = CompatibilityModel.load()
        assert loaded is not None
        assert loaded.trained is True

        loaded_proba = loaded.predict_proba(rows)
        np.testing.assert_array_almost_equal(original_proba, loaded_proba)

    def test_load_returns_none_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "app.config.settings.model_path",
            str(tmp_path / "nonexistent.joblib"),
        )
        assert CompatibilityModel.load() is None


# ---------------------------------------------------------------------------
# Metrics module
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_classification_metrics_keys(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.2, 0.8, 0.4, 0.1, 0.9])
        m = compute_classification_metrics(y_true, y_pred, y_proba)
        assert "accuracy" in m
        assert "f1" in m
        assert "precision" in m
        assert "recall" in m
        assert "roc_auc" in m
        assert "brier_score" in m

    def test_classification_single_class(self):
        y_true = np.array([1, 1, 1])
        y_pred = np.array([1, 1, 1])
        y_proba = np.array([0.9, 0.8, 0.95])
        m = compute_classification_metrics(y_true, y_pred, y_proba)
        assert m["roc_auc"] is None  # single class

    def test_optimal_threshold_range(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8])
        thresh = find_optimal_threshold(y_true, y_proba)
        assert 0.0 <= thresh <= 1.0

    def test_ndcg_perfect_ranking(self):
        y_true = np.array([1, 1, 0, 0])
        y_scores = np.array([0.9, 0.8, 0.2, 0.1])
        assert ndcg_at_k(y_true, y_scores, k=4) == pytest.approx(1.0)

    def test_precision_at_k_basic(self):
        y_true = np.array([1, 0, 1, 0, 0])
        y_scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
        # Top 3: indices 0(1), 1(0), 2(1) → precision = 2/3
        p = precision_at_k(y_true, y_scores, k=3)
        assert p == pytest.approx(2 / 3, rel=1e-6)

    def test_ranking_metrics_with_groups(self):
        group_ids = ["a", "a", "a", "b", "b", "b"]
        y_true = np.array([1, 0, 0, 1, 1, 0])
        y_scores = np.array([0.9, 0.3, 0.1, 0.8, 0.7, 0.2])
        m = compute_ranking_metrics(group_ids, y_true, y_scores, k=2)
        assert "ndcg@2" in m
        assert "precision@2" in m
