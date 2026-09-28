"""Feature engineering tests."""

import numpy as np
from app.ml.features import (
    NUMERIC_FEATURE_NAMES,
    detect_seniority,
    extract_numeric_features,
    extract_text_pair,
    title_appears_in_resume,
)
from app.nlp.parser import parse_resume


def _make_resume(text="Python SQL Docker 3 years experience"):
    return parse_resume(text)


def _make_job():
    return {
        "title": "Data Scientist",
        "description": "python sql machine learning statistics",
        "skills": ["python", "sql", "machine learning", "statistics"],
        "experience_required": 3,
    }


# ---------------------------------------------------------------------------
# Feature vector shape and content
# ---------------------------------------------------------------------------

def test_numeric_feature_count():
    resume = _make_resume()
    job = _make_job()
    features = extract_numeric_features(resume, job)
    assert features.shape == (len(NUMERIC_FEATURE_NAMES),), (
        f"Expected {len(NUMERIC_FEATURE_NAMES)} features, got {features.shape}"
    )
    assert features.shape == (13,)


def test_numeric_features_dtype():
    features = extract_numeric_features(_make_resume(), _make_job())
    assert features.dtype == np.float64


def test_skill_match_ratio():
    resume = parse_resume("Python SQL pandas")
    job = _make_job()  # skills: python, sql, machine learning, statistics
    features = extract_numeric_features(resume, job)
    # python and sql match → ratio = 2/4 = 0.5
    assert 0.4 <= features[0] <= 0.6, f"skill_match_ratio={features[0]}"


def test_cosine_sim_passthrough():
    features = extract_numeric_features(
        _make_resume(), _make_job(), cosine_sim=0.75,
    )
    assert features[11] == 0.75  # tfidf_cosine_sim index


def test_exp_gap_positive_when_overqualified():
    resume = parse_resume("Python SQL 10 years experience")
    job = {"title": "X", "description": "x", "skills": [], "experience_required": 3}
    features = extract_numeric_features(resume, job)
    # exp_gap = resume_exp - required = positive
    assert features[5] > 0, f"exp_gap should be positive, got {features[5]}"


def test_title_in_resume_feature():
    resume = parse_resume("Experienced Data Scientist with Python SQL")
    job = _make_job()
    features = extract_numeric_features(resume, job)
    assert features[12] == 1.0  # title_in_resume


# ---------------------------------------------------------------------------
# Seniority detection
# ---------------------------------------------------------------------------

def test_seniority_senior():
    assert detect_seniority("Senior Data Scientist") == 3


def test_seniority_junior():
    assert detect_seniority("Junior Developer") == 1


def test_seniority_none():
    assert detect_seniority("Python SQL Docker") == -1


def test_seniority_multiple_takes_highest():
    assert detect_seniority("Junior to Senior in 5 years") == 3


# ---------------------------------------------------------------------------
# Title matching
# ---------------------------------------------------------------------------

def test_title_exact_match():
    assert title_appears_in_resume("Data Scientist", "I am a Data Scientist")


def test_title_alias_match():
    assert title_appears_in_resume(
        "Software Engineer", "Worked as software developer for 3 years",
    )


def test_title_no_match():
    assert not title_appears_in_resume("Data Scientist", "I build websites")


# ---------------------------------------------------------------------------
# Text pair extraction
# ---------------------------------------------------------------------------

def test_text_pair_contains_separator():
    text = extract_text_pair(_make_resume(), _make_job())
    assert "[JOB]" in text


def test_text_pair_contains_resume_and_job():
    resume = parse_resume("Python expert with SQL")
    job = _make_job()
    text = extract_text_pair(resume, job)
    assert "Python" in text or "python" in text
    assert "Data Scientist" in text
