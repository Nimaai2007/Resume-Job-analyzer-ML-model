"""Text and entity normalization utilities."""

import re
import html


def normalize_text(text: str) -> str:
    """Clean and normalize raw text from document extraction.

    - Decode HTML entities
    - Remove HTML tags
    - Normalize whitespace
    - Remove special characters (preserving meaningful punctuation)
    - Normalize line breaks
    """
    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Normalize multiple spaces to single space
    text = re.sub(r"[ ]{2,}", " ", text)

    # Normalize multiple newlines to double newline
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading/trailing whitespace from each line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    return text.strip()


def normalize_education(text: str) -> list[str]:
    """Extract and normalize education entries from text."""
    degree_patterns = {
        "PhD": [r"\bph\.?d\.?\b", r"\bdoctorate\b", r"\bdoctoral\b"],
        "M.Tech": [r"\bm\.?tech\b", r"\bmaster\s*of\s*tech"],
        "M.E.": [r"\bm\.?e\.?\b"],
        "MBA": [r"\bmba\b", r"\bmaster\s*of\s*business"],
        "MCA": [r"\bmca\b", r"\bmaster\s*of\s*computer\s*application"],
        "M.Sc": [r"\bm\.?sc\.?\b", r"\bmaster\s*of\s*science"],
        "B.Tech": [r"\bb\.?tech\b", r"\bbachelor\s*of\s*tech"],
        "B.E.": [r"\bb\.?e\.?\b"],
        "BCA": [r"\bbca\b", r"\bbachelor\s*of\s*computer\s*application"],
        "B.Sc": [r"\bb\.?sc\.?\b", r"\bbachelor\s*of\s*science"],
        "Bachelor": [r"\bbachelor\b"],
        "Master": [r"\bmaster\b"],
        "Diploma": [r"\bdiploma\b"],
    }

    found: list[str] = []
    text_lower = text.lower()
    for degree, patterns in degree_patterns.items():
        for pattern in patterns:
            if re.search(pattern, text_lower):
                if degree not in found:
                    found.append(degree)
                break

    return found


def extract_section(text: str, section_names: set[str]) -> str:
    """Extract content of a named section from resume text.

    Parameters
    ----------
    text : str
        Full resume text.
    section_names : set[str]
        Lowercase section header names to look for (e.g., {"experience", "work experience"}).

    Returns
    -------
    str
        Content of the section, or empty string if not found.
    """
    lines = text.splitlines()
    result: list[str] = []
    active = False

    # Headers that signal the end of a section
    all_sections = {
        "experience", "work experience", "employment", "education",
        "skills", "projects", "certifications", "summary", "profile",
        "achievements", "awards", "publications", "references",
        "objective", "interests", "hobbies", "languages",
        "technical skills", "professional experience",
    }

    for line in lines:
        key = re.sub(r"[^a-z ]", "", line.lower()).strip()

        if any(key == n or key.startswith(n + " ") for n in section_names):
            active = True
            continue

        if active and re.match(r"^[A-Z][A-Za-z &/]+:?$", line.strip()):
            normalized_key = re.sub(r"[^a-z ]", "", line.lower()).strip()
            if normalized_key in all_sections and normalized_key not in section_names:
                active = False

        if active:
            result.append(line)

    return "\n".join(result)


def extract_certifications(text: str) -> list[str]:
    """Extract certification mentions from text."""
    patterns = [
        r"(?i)(?:certified|certification|certificate)[:\s\-]+([^\n]{2,100})",
        r"(?i)(AWS\s+(?:Certified|Solutions?\s+Architect|Developer)[^\n]{0,60})",
        r"(?i)(Google\s+(?:Cloud|Professional)[^\n]{0,60})",
        r"(?i)(Azure\s+(?:Fundamentals|Administrator|Developer)[^\n]{0,60})",
        r"(?i)(PMP|CISSP|CISA|CKA|CKAD|CompTIA\s+\w+)",
    ]
    certs: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            cert = match.group(1).strip() if match.lastindex else match.group(0).strip()
            if cert and cert not in certs and len(cert) > 3:
                certs.append(cert)
    return certs
