"""Model loading and inference — separated from training.

Loads a pre-trained model from disk and provides prediction methods.
Does NOT train models — that happens in the training pipeline.
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

logger = logging.getLogger(__name__)

_CACHED_MODEL = None
_CACHED_MODEL_PATH: Optional[str] = None


def load_model(model_path: str = "models/matcher.joblib"):
    """Load a trained model from disk.

    Returns the model object or None if loading fails.
    """
    global _CACHED_MODEL, _CACHED_MODEL_PATH

    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == model_path:
        return _CACHED_MODEL

    if not os.path.exists(model_path):
        # Try legacy path
        legacy_path = "models/model.joblib"
        if os.path.exists(legacy_path):
            model_path = legacy_path
            logger.info("Using legacy model path: %s", legacy_path)
        else:
            logger.warning("No trained model found at %s", model_path)
            return None

    try:
        model = joblib.load(model_path)
        _CACHED_MODEL = model
        _CACHED_MODEL_PATH = model_path
        logger.info("Model loaded from %s", model_path)
        return model
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        return None


def predict_compatibility(model, resume: dict, job: dict) -> float:
    """Predict compatibility score between a resume and a job.

    Parameters
    ----------
    model : CompatibilityModel
        Loaded trained model.
    resume : dict
        Parsed resume profile.
    job : dict
        Job record with title, description, skills, experience_required.

    Returns
    -------
    float
        Compatibility score between 0.0 and 1.0.
    """
    if model is None or not getattr(model, "trained", False):
        return _heuristic_score(resume, job)

    try:
        row = {
            "resume": resume,
            "job": job,
            "market": {"demand": 0.5, "momentum": 0.0},
        }
        proba = model.predict_proba([row])
        return float(np.clip(proba[0], 0.0, 1.0))
    except Exception as exc:
        logger.warning("Model prediction failed, using heuristic: %s", exc)
        return _heuristic_score(resume, job)


def _heuristic_score(resume: dict, job: dict) -> float:
    """Simple heuristic scoring when no trained model is available.

    Used as a fallback to ensure the system is always functional.
    """
    required = set(job.get("skills", []))
    have = set(resume.get("skills", []))

    if not required:
        return 0.5

    # Skill overlap
    overlap = len(required & have) / len(required)

    # Experience factor
    exp_req = float(job.get("experience_required", 0) or 0)
    exp_have = float(resume.get("experience_years", 0) or 0)
    if exp_req > 0:
        exp_factor = min(1.0, exp_have / exp_req)
    else:
        exp_factor = min(1.0, exp_have / 5.0)

    # Education factor
    edu_match = 1.0 if job.get("education_required", "") and resume.get("education") else 0.7

    score = 0.5 * overlap + 0.3 * exp_factor + 0.2 * edu_match
    return round(max(0.0, min(1.0, score)), 4)


def load_metadata(metadata_path: str = "models/metadata.json") -> dict[str, Any]:
    """Load model metadata from JSON."""
    import json

    if not os.path.exists(metadata_path):
        return {}
    try:
        with open(metadata_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}
