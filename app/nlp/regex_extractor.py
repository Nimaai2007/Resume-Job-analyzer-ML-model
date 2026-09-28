"""Regex-based extraction of structured information from resume text.

Extracts: email, phone, URLs, LinkedIn, years of experience, dates, GPA/CGPA.
"""

import re
from typing import Any


def extract_emails(text: str) -> list[str]:
    """Extract email addresses from text."""
    pattern = r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    return list(set(re.findall(pattern, text)))


def extract_phones(text: str) -> list[str]:
    """Extract phone numbers from text."""
    pattern = r"(?:\+?\d[\d ()\-]{8,}\d)"
    matches = re.findall(pattern, text)
    # Normalize: remove extra spaces
    return [re.sub(r"\s+", " ", m.strip()) for m in matches]


def extract_urls(text: str) -> list[str]:
    """Extract URLs from text."""
    pattern = r"https?://[^\s,)>\]\"']+"
    return list(set(re.findall(pattern, text)))


def extract_linkedin(text: str) -> str | None:
    """Extract LinkedIn profile URL."""
    pattern = r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+"
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(0) if match else None


def extract_experience_years(text: str) -> float:
    """Extract years of experience from text.

    Looks for patterns like:
    - "5 years of experience"
    - "3+ years experience"
    - "Jan 2018 - Present" date ranges
    """
    # Direct mention: "X years of experience"
    direct = re.findall(
        r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)",
        text,
        re.IGNORECASE,
    )
    if direct:
        return float(max(int(y) for y in direct))

    # Date range extraction
    from datetime import date

    spans = re.findall(
        r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{4})"
        r"\s*[-–]\s*"
        r"(Present|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{4})",
        text,
        re.IGNORECASE,
    )
    total_years = 0.0
    for start_str, end_str in spans:
        start_year = _extract_year(start_str)
        end_year = _extract_year(end_str) if end_str.lower() != "present" else date.today().year
        if start_year and end_year:
            total_years += max(0, end_year - start_year)

    return round(min(total_years, 50), 1)


def _extract_year(s: str) -> int | None:
    """Extract a 4-digit year from a string."""
    m = re.search(r"\d{4}", s)
    return int(m.group()) if m else None


def extract_gpa(text: str) -> float | None:
    """Extract GPA or CGPA from text."""
    patterns = [
        r"(?:CGPA|GPA|C\.G\.P\.A)\s*[:\-]?\s*(\d+\.?\d*)\s*/?\s*(?:10|4\.0|4)?",
        r"(\d+\.?\d*)\s*/\s*(?:10|4\.0|4)\s*(?:CGPA|GPA|C\.G\.P\.A)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                val = float(match.group(1))
                if 0 < val <= 10:
                    return val
            except ValueError:
                continue
    return None


def extract_name(text: str) -> str:
    """Attempt to extract candidate name (heuristic: first non-empty, non-email line)."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "@" in line:
            continue
        if re.match(r"^https?://", line):
            continue
        if re.match(r"^[\d()+\-\s]+$", line):
            continue
        # Likely a name if it's short and mostly alphabetic
        if len(line) <= 60 and re.match(r"^[A-Za-z\s.\-']+$", line):
            return line[:120]
        # If first line has mixed content, take first portion
        if len(line) <= 120:
            return line[:120]
        break
    return ""


def extract_all(text: str) -> dict[str, Any]:
    """Extract all regex-based information from resume text."""
    emails = extract_emails(text)
    phones = extract_phones(text)
    return {
        "name": extract_name(text),
        "email": emails[0] if emails else "",
        "phone": phones[0] if phones else "",
        "linkedin": extract_linkedin(text),
        "urls": extract_urls(text),
        "experience_years": extract_experience_years(text),
        "gpa": extract_gpa(text),
    }
