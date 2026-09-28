"""Skill gap analysis service."""

from typing import Any

from app.nlp.skill_extractor import normalize_skill


def analyze_skill_gaps(
    profile: dict[str, Any],
    recommendations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute skill gaps for each recommended role.

    Parameters
    ----------
    profile : dict
        Candidate profile with 'skills' key.
    recommendations : list[dict]
        Ranked recommendations from recommendation_service.

    Returns
    -------
    list[dict]
        Each entry has: title, already_have, missing, coverage_pct.
    """
    candidate_skills = set(profile.get("skills", []))
    gaps: list[dict[str, Any]] = []

    for rec in recommendations:
        required = set(rec.get("matched_skills", []) + rec.get("missing_skills", []))
        have = sorted(candidate_skills & required)
        missing = sorted(required - candidate_skills)
        coverage = round(100 * len(have) / len(required), 1) if required else 100.0

        gaps.append({
            "title": rec.get("title", ""),
            "job_id": rec.get("job_id", ""),
            "already_have": have,
            "missing": missing,
            "coverage_pct": coverage,
        })

    return gaps


def get_overall_skill_gaps(
    profile: dict[str, Any],
    recommendations: list[dict[str, Any]],
    top_n: int = 15,
) -> list[str]:
    """Get the most common missing skills across top recommendations.

    Returns a sorted list of skill names appearing most frequently
    in the 'missing_skills' of the top recommendations.
    """
    skill_freq: dict[str, int] = {}
    candidate_skills = set(profile.get("skills", []))

    for rec in recommendations:
        for skill in rec.get("missing_skills", []):
            normalized = normalize_skill(skill)
            if normalized not in candidate_skills:
                skill_freq[normalized] = skill_freq.get(normalized, 0) + 1

    # Sort by frequency descending
    sorted_skills = sorted(skill_freq.items(), key=lambda x: x[1], reverse=True)
    return [s for s, _ in sorted_skills[:top_n]]
