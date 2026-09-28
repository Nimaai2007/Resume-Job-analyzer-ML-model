"""API route: Job matching and data endpoints."""

import logging

from fastapi import APIRouter

from app.ml.ranking import load_jobs
from app.nlp.skill_extractor import get_skill_dictionary

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/roles")
async def list_roles():
    """List all available job roles in the dataset."""
    jobs = load_jobs()
    roles = [
        {
            "job_id": j["job_id"],
            "title": j["title"],
            "industry": j["industry"],
            "experience_required": j["experience_required"],
            "skills_count": len(j.get("skills", [])),
        }
        for j in jobs
    ]
    return {"count": len(roles), "roles": roles}


@router.get("/skills")
async def list_skills():
    """List all skills in the skill dictionary."""
    skill_dict = get_skill_dictionary()
    skills = sorted(skill_dict.keys())
    return {"count": len(skills), "skills": skills}
