"""API route: Resume analysis endpoint."""

import logging
import uuid
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.analysis_service import analyze_resume
from app.services.recommendation_service import get_recommendations
from app.services.skill_gap_service import get_overall_skill_gaps
from app.services.explanation_service import explain_all_matches

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Upload a resume and get full analysis with recommendations.

    Accepts: PDF, DOCX, TXT, PNG, JPG/JPEG
    Returns: candidate profile, job recommendations, skill gaps, explanations.
    """
    # Validate file type
    allowed = (".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg")
    if not file.filename or not file.filename.lower().endswith(allowed):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Accepted: {', '.join(allowed)}",
        )

    # Read content
    content = await file.read()
    if len(content) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 8 MB limit")

    try:
        # Step 1: Analyze resume → profile
        profile = await analyze_resume(file.filename, content)

        if len(profile.get("skills", [])) == 0 and profile.get("experience_years", 0) == 0:
            logger.warning("Very little information extracted from resume")

        # Step 2: Get job recommendations
        recommendations = get_recommendations(profile)

        # Step 3: Skill gap analysis
        skill_gaps = get_overall_skill_gaps(profile, recommendations)

        # Step 4: Explanations
        explanations = explain_all_matches(profile, recommendations)

        # Build response (exclude raw_text for privacy)
        candidate = {k: v for k, v in profile.items() if k != "raw_text"}

        return {
            "request_id": str(uuid.uuid4()),
            "candidate": candidate,
            "recommendations": recommendations,
            "skill_gaps": skill_gaps,
            "explanations": explanations,
        }

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Resume analysis failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")
