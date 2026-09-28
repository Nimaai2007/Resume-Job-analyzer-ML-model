"""Explanation service — generates human-readable explanations for match results."""

from typing import Any


def explain_match(
    profile: dict[str, Any],
    recommendation: dict[str, Any],
) -> dict[str, Any]:
    """Generate a human-readable explanation for why a job matched.

    Parameters
    ----------
    profile : dict
        Candidate profile.
    recommendation : dict
        A single job recommendation.

    Returns
    -------
    dict
        Explanation with skill_match, experience_comparison, education_comparison,
        matched_skills, missing_skills, and summary.
    """
    compatibility = recommendation.get("compatibility_score", 0)
    skill_match = recommendation.get("skill_match", 0)
    exp_match = recommendation.get("experience_match", "Unknown")
    edu_match = recommendation.get("education_match", "Unknown")
    matched = recommendation.get("matched_skills", [])
    missing = recommendation.get("missing_skills", [])
    title = recommendation.get("title", "Unknown Role")

    # Build summary explanation
    reasons: list[str] = []

    if skill_match >= 80:
        reasons.append(f"Strong skill alignment ({skill_match}% of required skills matched)")
    elif skill_match >= 50:
        reasons.append(f"Moderate skill overlap ({skill_match}% of required skills matched)")
    else:
        reasons.append(f"Limited skill overlap ({skill_match}% of required skills matched)")

    if exp_match == "Strong":
        reasons.append("Experience level meets or exceeds requirements")
    elif exp_match == "Moderate":
        reasons.append("Experience is close to requirements")
    else:
        reasons.append("May need more experience for this role")

    if edu_match == "Strong":
        reasons.append("Education background aligns well")
    elif edu_match == "Moderate":
        reasons.append("Education partially matches")

    if missing:
        reasons.append(f"Consider developing: {', '.join(missing[:5])}")

    return {
        "title": title,
        "compatibility_score": compatibility,
        "skill_match_pct": skill_match,
        "experience_match": exp_match,
        "education_match": edu_match,
        "matched_skills": matched,
        "missing_skills": missing,
        "reasons": reasons,
        "summary": " | ".join(reasons[:3]),
    }


def explain_all_matches(
    profile: dict[str, Any],
    recommendations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate explanations for all recommendations."""
    return [explain_match(profile, rec) for rec in recommendations]
