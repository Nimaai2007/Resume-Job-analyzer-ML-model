"""Centralized feature engineering for the compatibility model.

Extracts numeric features from resume/job/market data and prepares text
representations for TF-IDF vectorization.
"""

import math
import re
from typing import Any

import numpy as np

from app.nlp.parser import TITLE_ALIASES, normalize_skill


# ---------------------------------------------------------------------------
# Seniority detection
# ---------------------------------------------------------------------------

_SENIORITY_LEVELS = {
    "intern": 0, "trainee": 0,
    "junior": 1, "entry": 1, "associate": 1,
    "mid": 2, "intermediate": 2,
    "senior": 3, "sr": 3, "lead": 3,
    "staff": 4, "principal": 4, "architect": 4,
    "director": 5, "vp": 5, "head": 5,
}

_SENIORITY_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _SENIORITY_LEVELS) + r")\b",
    re.IGNORECASE,
)


def detect_seniority(text: str) -> int:
    """Return the highest seniority level found in *text* (0-5), or -1 if none."""
    matches = _SENIORITY_RE.findall(text.lower())
    if not matches:
        return -1
    return max(_SENIORITY_LEVELS.get(m.lower(), -1) for m in matches)


# ---------------------------------------------------------------------------
# Title matching
# ---------------------------------------------------------------------------

def _build_alias_set() -> set[str]:
    """Return lowered set of all known job title variants."""
    aliases = set()
    for k, v in TITLE_ALIASES.items():
        aliases.add(k.lower())
        aliases.add(v.lower())
    return aliases


_ALIAS_SET = _build_alias_set()


def title_appears_in_resume(job_title: str, resume_text: str) -> bool:
    """Check whether the job title (or a known alias) appears in the resume."""
    low = resume_text.lower()
    title_low = job_title.lower().strip()
    if title_low in low:
        return True
    # Check aliases
    canonical = TITLE_ALIASES.get(title_low, title_low)
    if canonical in low:
        return True
    # Check reverse aliases (keys whose value == canonical)
    for alias, canon in TITLE_ALIASES.items():
        if canon == canonical and alias in low:
            return True
    return False


# ---------------------------------------------------------------------------
# Numeric feature extraction  (5 → 13 features)
# ---------------------------------------------------------------------------

NUMERIC_FEATURE_NAMES = [
    "skill_match_ratio",
    "skill_match_count",
    "missing_skill_count",
    "resume_skill_count",
    "exp_match",
    "exp_gap",
    "education_match",
    "demand",
    "momentum",
    "resume_text_len",
    "job_text_len",
    "tfidf_cosine_sim",
    "title_in_resume",
]


def extract_numeric_features(
    resume: dict[str, Any],
    job: dict[str, Any],
    market: dict[str, Any] | None = None,
    cosine_sim: float = 0.0,
) -> np.ndarray:
    """Return a 1-D float array of 13 numeric features.

    Parameters
    ----------
    resume : dict
        Parsed resume (from ``parse_resume``).
    job : dict
        Job descriptor with keys *title*, *description*, *skills*,
        *experience_required*.
    market : dict, optional
        Market statistics with keys *demand* and *momentum*.
    cosine_sim : float
        Precomputed TF-IDF cosine similarity between the resume and job
        texts.  Pass 0.0 during feature-matrix construction when the
        cosine similarity column will be filled in bulk afterwards.
    """
    market = market or {}

    required = set(job.get("skills", []))
    have = set(resume.get("skills", []))
    matched = required & have

    skill_match_ratio = len(matched) / max(1, len(required))
    skill_match_count = float(len(matched))
    missing_skill_count = float(len(required - have))
    resume_skill_count = float(len(have))

    exp_req = float(job.get("experience_required", 0) or 0)
    exp = float(resume.get("experience_years", 0) or 0)
    if exp_req > 0:
        exp_match = min(1.0, exp / exp_req)
    else:
        exp_match = min(1.0, exp / 5.0)
    exp_gap = exp - exp_req  # signed: positive = over-qualified

    education_match = (
        1.0
        if job.get("education_required", "").lower()
        in " ".join(resume.get("education", [])).lower()
        else 0.6
    )

    demand = float(market.get("demand", 0.0))
    momentum = float(market.get("momentum", 0.0))

    resume_text = resume.get("raw_text", "")
    job_text = job.get("description", "")
    resume_text_len = math.log1p(len(resume_text))
    job_text_len = math.log1p(len(job_text))

    title_in = 1.0 if title_appears_in_resume(
        job.get("title", ""), resume_text
    ) else 0.0

    return np.array(
        [
            skill_match_ratio,
            skill_match_count,
            missing_skill_count,
            resume_skill_count,
            exp_match,
            exp_gap,
            education_match,
            demand,
            momentum,
            resume_text_len,
            job_text_len,
            cosine_sim,
            title_in,
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Text pair for TF-IDF
# ---------------------------------------------------------------------------

def extract_text_pair(resume: dict[str, Any], job: dict[str, Any]) -> str:
    """Return the concatenated text fed to the TF-IDF vectorizer.

    Format:  ``<resume text> <resume skills> [JOB] <title> <desc> <job skills>``
    """
    return (
        resume.get("raw_text", "")
        + " "
        + " ".join(resume.get("skills", []))
        + " [JOB] "
        + job.get("title", "")
        + " "
        + job.get("description", "")
        + " "
        + " ".join(job.get("skills", []))
    )
