"""Smoke tests — quick sanity checks that imports and basic wiring work."""

from app.ml.model import CompatibilityModel
from app.ml.features import NUMERIC_FEATURE_NAMES, extract_numeric_features
from app.ml.metrics import compute_classification_metrics
from app.ml.experiment_tracker import ExperimentTracker


def test_model_class_exists():
    assert CompatibilityModel is not None


def test_feature_names_count():
    assert len(NUMERIC_FEATURE_NAMES) == 13


def test_metrics_import():
    assert callable(compute_classification_metrics)


def test_experiment_tracker_instantiates(tmp_path):
    tracker = ExperimentTracker(experiments_dir=str(tmp_path))
    assert tracker.experiments_dir.exists()


def test_experiment_tracker_log_and_list(tmp_path):
    tracker = ExperimentTracker(experiments_dir=str(tmp_path))
    path = tracker.log_run(
        hyperparameters={"lr": 0.1},
        cv_metrics={"roc_auc_mean": 0.85},
        training_rows=100,
    )
    assert path.exists()
    experiments = tracker.list_experiments()
    assert len(experiments) == 1
    assert experiments[0]["cv_metrics"]["roc_auc_mean"] == 0.85
