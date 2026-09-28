"""Tests for the NLP profile builder."""

from app.nlp.profile_builder import build_profile


def test_skill_extraction():
    text = "Jane Doe\nEmail: jane@example.com\nSkills: Python, SQL, Docker and some React."
    profile = build_profile(text)
    skills = profile["skills"]
    assert "python" in skills
    assert "sql" in skills
    assert "docker" in skills
    assert "react" in skills


def test_contact_extraction():
    text = "Jane Doe\njane@example.com\n+91 9876543210\nhttps://linkedin.com/in/janedoe"
    profile = build_profile(text)
    assert profile["email"] == "jane@example.com"
    assert "9876543210" in profile["phone"]
    assert "linkedin.com/in/janedoe" in profile["linkedin"]


def test_experience_extraction():
    text = "Senior Developer with 5+ years of experience in Python."
    profile = build_profile(text)
    assert profile["experience_years"] == 5.0
