"""Build a structured candidate profile from resume text.

Combines regex extraction, skill dictionary matching, spaCy NER,
and section parsing into a single profile structure.
"""

import logging
from typing import Any

from app.nlp.normalizer import (
    extract_certifications,
    extract_section,
    normalize_education,
    normalize_text,
)
from app.nlp.ner import extract_entities, extract_job_titles_from_ner
from app.nlp.regex_extractor import extract_all as extract_regex
from app.nlp.skill_extractor import extract_skills

logger = logging.getLogger(__name__)


def build_profile(raw_text: str) -> dict[str, Any]:
    """Build a structured candidate profile from resume text.

    Parameters
    ----------
    raw_text : str
        Raw text extracted from the resume document.

    Returns
    -------
    dict
        Structured profile with keys: name, email, phone, linkedin,
        skills, education, experience_years, job_titles, organizations,
        certifications, projects, raw_text.
    """
    # Normalize text
    text = normalize_text(raw_text)
    logger.info("NLP extraction started (%d characters)", len(text))

    # Regex-based extraction
    regex_data = extract_regex(text)
    logger.info("Regex extraction completed")

    # Skill dictionary extraction
    skills = extract_skills(text)
    logger.info("Skills extracted: %d", len(skills))

    # Education extraction
    education = normalize_education(text)

    # Section extraction
    experience_text = extract_section(text, {"experience", "work experience", "employment", "professional experience"})
    education_text = extract_section(text, {"education"})
    projects_text = extract_section(text, {"projects"})

    # Certifications
    certifications = extract_certifications(text)

    # spaCy NER (supplementary)
    ner_entities = extract_entities(text)

    # Job titles: combine regex and NER
    job_titles = extract_job_titles_from_ner(text)

    # Organizations: from NER
    organizations = ner_entities.get("organizations", [])

    # Name: prefer regex extraction, fall back to NER
    name = regex_data.get("name", "")
    if not name and ner_entities.get("persons"):
        name = ner_entities["persons"][0]

    # Experience years: from regex
    experience_years = regex_data.get("experience_years", 0)

    profile = {
        "name": name,
        "email": regex_data.get("email", ""),
        "phone": regex_data.get("phone", ""),
        "linkedin": regex_data.get("linkedin"),
        "skills": skills,
        "education": education,
        "experience_years": experience_years,
        "job_titles": job_titles,
        "organizations": organizations,
        "certifications": certifications,
        "projects": projects_text,
        "gpa": regex_data.get("gpa"),
        "raw_text": text,
    }

    logger.info("Candidate profile built: %s, %d skills, %.1f years experience",
                name[:30] if name else "Unknown", len(skills), experience_years)

    return profile
