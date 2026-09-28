"""Job ranking by compatibility score.

Takes a candidate profile, compares against all local jobs,
generates features, runs ML prediction, and ranks results.
"""

import csv
import logging
from pathlib import Path
from typing import Any

from app.nlp.skill_extractor import extract_skills, normalize_skill

logger = logging.getLogger(__name__)


def load_jobs(dataset_path: str = "data/jobs.csv") -> list[dict[str, Any]]:
    """Load local job dataset from CSV.

    Returns a list of job records, each with keys:
    job_id, job_title, job_description, required_skills, education_required,
    experience_required, industry, location, employment_type.
    """
    path = Path(dataset_path)
    if not path.exists():
        logger.warning("Job dataset not found at %s", dataset_path)
        return []

    jobs: list[dict[str, Any]] = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                # Parse skills from pipe-separated string
                skills_raw = row.get("required_skills", "")
                skills = [normalize_skill(s.strip()) for s in skills_raw.split("|") if s.strip()]

                jobs.append({
                    "job_id": row.get("job_id", ""),
                    "title": row.get("job_title", ""),
                    "description": row.get("job_description", ""),
                    "skills": skills,
                    "education_required": row.get("education_required", ""),
                    "experience_required": float(row.get("experience_required", 0) or 0),
                    "industry": row.get("industry", ""),
                    "location": row.get("location", ""),
                    "employment_type": row.get("employment_type", ""),
                })
    except Exception as exc:
        logger.error("Failed to load job dataset: %s", exc)

    logger.info("Loaded %d jobs from %s", len(jobs), dataset_path)
    return jobs


def rank_jobs(
    profile: dict[str, Any],
    jobs: list[dict[str, Any]],
    predict_fn,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Rank jobs by compatibility with the candidate profile.

    Parameters
    ----------
    profile : dict
        Structured candidate profile.
    jobs : list[dict]
        List of job records.
    predict_fn : callable
        Function(resume, job) -> float compatibility score.
    top_n : int
        Number of top recommendations to return.

    Returns
    -------
    list[dict]
        Ranked job recommendations with scores and metadata.
    """
    if not jobs:
        logger.warning("No jobs to rank")
        return []

    # Build resume dict in the format expected by the model
    resume = {
        "skills": profile.get("skills", []),
        "experience_years": profile.get("experience_years", 0),
        "education": profile.get("education", []),
        "raw_text": profile.get("raw_text", ""),
        "contact": {
            "name": profile.get("name", ""),
            "email": profile.get("email", ""),
            "phone": profile.get("phone", ""),
        },
        "certifications": profile.get("certifications", []),
        "projects": profile.get("projects", ""),
        "achievements": "",
        "experience_text": "",
        "education_text": "",
    }

    results: list[dict[str, Any]] = []
    candidate_skills = set(profile.get("skills", []))

    logger.info("Evaluating %d jobs", len(jobs))

    for job in jobs:
        score = predict_fn(resume, job)

        required_skills = set(job.get("skills", []))
        matched_skills = sorted(candidate_skills & required_skills)
        missing_skills = sorted(required_skills - candidate_skills)

        skill_match_pct = (
            round(100 * len(matched_skills) / len(required_skills), 1)
            if required_skills else 0.0
        )

        # Experience comparison
        exp_required = job.get("experience_required", 0)
        exp_have = profile.get("experience_years", 0)
        if exp_required > 0:
            if exp_have >= exp_required:
                exp_match = "Strong"
            elif exp_have >= exp_required * 0.7:
                exp_match = "Moderate"
            else:
                exp_match = "Weak"
        else:
            exp_match = "Strong" if exp_have > 0 else "Moderate"

        # Education comparison
        edu_required = job.get("education_required", "").lower()
        candidate_edu = [e.lower() for e in profile.get("education", [])]
        if not edu_required or any(edu_required in e or e in edu_required for e in candidate_edu):
            edu_match = "Strong"
        elif candidate_edu:
            edu_match = "Moderate"
        else:
            edu_match = "Weak"

        results.append({
            "job_id": job.get("job_id", ""),
            "title": job.get("title", ""),
            "compatibility_score": round(score * 100, 1),
            "skill_match": skill_match_pct,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills[:8],
            "experience_match": exp_match,
            "education_match": edu_match,
            "industry": job.get("industry", ""),
            "location": job.get("location", ""),
            "employment_type": job.get("employment_type", ""),
        })

    # Sort by compatibility score descending
    results.sort(key=lambda x: x["compatibility_score"], reverse=True)

    logger.info("Recommendations generated: top score %.1f",
                results[0]["compatibility_score"] if results else 0)

    return results[:top_n]
