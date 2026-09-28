"""Lightweight local experiment tracker.

Logs every training run as a JSON file under the experiments directory.
No external server required — all state lives on the local filesystem.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings


def _git_commit_hash() -> str | None:
    """Return the short git commit hash, or None if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _library_versions() -> dict[str, str]:
    """Return versions of key ML libraries."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for lib in ("scikit-learn", "lightgbm", "numpy", "pandas", "scipy", "optuna"):
        try:
            mod = __import__(lib.replace("-", "_").replace("scikit_learn", "sklearn"))
            versions[lib] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[lib] = "not installed"
    return versions


def data_hash(rows: list, labels: list) -> str:
    """Return a SHA-256 hex digest summarising the training data."""
    h = hashlib.sha256()
    h.update(str(len(rows)).encode())
    h.update(str(len(labels)).encode())
    for label in labels:
        h.update(str(label).encode())
    # Sample first 100 rows to keep it fast
    for row in rows[:100]:
        h.update(json.dumps(row.get("job", {}).get("title", ""), sort_keys=True).encode())
    return h.hexdigest()


class ExperimentTracker:
    """Log, list, and compare training experiments."""

    def __init__(self, experiments_dir: str | None = None):
        self.experiments_dir = Path(
            experiments_dir or settings.model_experiments_dir
        )
        self.experiments_dir.mkdir(parents=True, exist_ok=True)

    def log_run(
        self,
        *,
        hyperparameters: dict[str, Any],
        cv_metrics: dict[str, Any],
        fold_metrics: list[dict[str, Any]] | None = None,
        data_hash_value: str = "",
        training_rows: int = 0,
        training_duration_seconds: float = 0.0,
        feature_importance: dict[str, float] | None = None,
        optimal_threshold: float = 0.5,
        notes: str = "",
    ) -> Path:
        """Log a single experiment run and return the path to the JSON file."""
        ts = datetime.now(timezone.utc)
        run_id = ts.strftime("%Y%m%dT%H%M%SZ")
        filename = f"run_{run_id}.json"

        record = {
            "run_id": run_id,
            "timestamp": ts.isoformat(),
            "model_version": settings.model_version,
            "git_commit": _git_commit_hash(),
            "library_versions": _library_versions(),
            "hyperparameters": hyperparameters,
            "cv_metrics": cv_metrics,
            "fold_metrics": fold_metrics or [],
            "data_hash": data_hash_value,
            "training_rows": training_rows,
            "training_duration_seconds": round(training_duration_seconds, 2),
            "feature_importance": feature_importance or {},
            "optimal_threshold": optimal_threshold,
            "notes": notes,
        }

        path = self.experiments_dir / filename
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return path

    def list_experiments(
        self, sort_by: str = "timestamp", descending: bool = True,
    ) -> list[dict[str, Any]]:
        """Return all logged experiments, sorted by the given key."""
        experiments = []
        for p in self.experiments_dir.glob("run_*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                experiments.append(data)
            except Exception:
                continue

        def _sort_key(exp: dict) -> Any:
            if sort_by == "timestamp":
                return exp.get("timestamp", "")
            # Try to sort by a metric inside cv_metrics
            return exp.get("cv_metrics", {}).get(sort_by, 0) or 0

        experiments.sort(key=_sort_key, reverse=descending)
        return experiments

    def best_experiment(self, metric: str = "roc_auc") -> dict[str, Any] | None:
        """Return the experiment with the highest value of *metric*."""
        experiments = self.list_experiments(sort_by=metric, descending=True)
        return experiments[0] if experiments else None
