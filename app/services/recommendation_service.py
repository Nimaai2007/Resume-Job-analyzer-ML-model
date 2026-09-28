"""Recommendation service — profile → features → prediction → ranking."""

import logging
from functools import partial
from typing import Any

from app.ml.predictor import load_model, predict_compatibility
from app.ml.ranking import load_jobs, rank_jobs

logger = logging.getLogger(__name__)


def get_recommendations(
    profile: dict[str, Any],
    model_path: str = "models/matcher.joblib",
    dataset_path: str = "data/jobs.csv",
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Generate job recommendations for a candidate profile.

    Parameters
    ----------
    profile : dict
        Structured candidate profile from profile_builder.
    model_path : str
        Path to trained model file.
    dataset_path : str
        Path to local job dataset CSV.
    top_n : int
        Number of recommendations to return.

    Returns
    -------
    list[dict]
        Ranked job recommendations.
    """
    logger.info("Loading matching model")
    model = load_model(model_path)

    logger.info("Loading job dataset")
    jobs = load_jobs(dataset_path)

    if not jobs:
        logger.warning("No jobs in dataset — cannot generate recommendations")
        return []

    # Create prediction function bound to the loaded model
    predict_fn = partial(predict_compatibility, model)

    logger.info("Matching against %d jobs", len(jobs))
    recommendations = rank_jobs(profile, jobs, predict_fn, top_n=top_n)

    return recommendations
