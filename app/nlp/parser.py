import re
from datetime import date
from typing import Any
from pypdf import PdfReader
from docx import Document

SKILLS = {
    "python","java","javascript","typescript","c++","c#","sql","r","go","rust",
    "pandas","numpy","scikit-learn","tensorflow","pytorch","keras","spark",
    "aws","azure","gcp","docker","kubernetes","terraform","linux","git",
    "postgresql","mysql","mongodb","redis","fastapi","django","flask",
    "react","next.js","node.js","power bi","tableau","excel","machine learning",
    "deep learning","nlp","computer vision","data analysis","statistics",
    "communication","leadership","problem solving","project management"
}
TITLE_ALIASES = {
    "ml engineer":"machine learning engineer", "machine-learning engineer":"machine learning engineer",
    "data scientist":"data scientist", "data analyst":"data analyst",
    "software developer":"software engineer", "software engineer":"software engineer",
    "backend developer":"backend engineer", "frontend developer":"frontend engineer",
    "devops engineer":"devops engineer", "cloud engineer":"cloud engineer",
}

def extract_text(filename: str, content: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        import io
        reader = PdfReader(io.BytesIO(content))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if lower.endswith(".docx"):
        import io
        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs)
    if lower.endswith(".txt"):
        return content.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Use PDF, DOCX or TXT.")

def normalize_skill(s: str) -> str:
    s = s.lower().strip()
    aliases = {"ml":"machine learning","ai":"artificial intelligence",
               "js":"javascript","ts":"typescript","k8s":"kubernetes"}
    return aliases.get(s, s)

def extract_skills(text: str):
    low = text.lower()
    found = set()
    for s in SKILLS:
        if re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])", low):
            found.add(normalize_skill(s))
    return sorted(found)

def extract_contact(text: str):
    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phones = re.findall(r"(?:\+?\d[\d ()-]{8,}\d)", text)
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    name = lines[0] if lines and "@" not in lines[0] else ""
    return {"name": name[:120], "email": emails[0] if emails else "", "phone": phones[0] if phones else ""}

def section(text: str, names):
    lines = text.splitlines()
    out, active = [], False
    for line in lines:
        key = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if any(key == n or key.startswith(n + " ") for n in names):
            active = True
            continue
        if active and re.match(r"^[A-Z][A-Za-z &/]+:?$", line.strip()):
            if re.sub(r"[^a-z ]", "", line.lower()).strip() in {
                "experience","education","skills","projects","certifications","summary","profile","achievements"
            }:
                active = False
        if active:
            out.append(line)
    return "\n".join(out)

def parse_experience(text: str):
    # Conservative duration extraction; validate on labeled data before production use.
    spans = re.findall(
        r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{4})\s*[-–]\s*(Present|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{4})",
        text, re.I
    )
    years = 0.0
    for start, end in spans:
        def yr(s):
            m = re.search(r"\d{4}", s)
            return int(m.group()) if m else date.today().year
        years += max(0, yr(end) - yr(start))
    return round(min(years, 50), 1)

def extract_education(text: str):
    degrees = []
    for d in ["bachelor", "master", "phd", "b.tech", "m.tech", "b.e.", "m.e.", "mba", "bca", "mca"]:
        if d in text.lower():
            degrees.append(d.upper())
    return sorted(set(degrees))

def parse_resume(text: str) -> dict[str, Any]:
    skills = extract_skills(text)
    return {
        "contact": extract_contact(text),
        "skills": skills,
        "experience_years": parse_experience(text),
        "education": extract_education(text),
        "certifications": re.findall(r"(?i)(?:certified|certification|certificate)[:\s-]+([^\n]{2,100})", text),
        "projects": section(text, {"projects"}),
        "achievements": section(text, {"achievements"}),
        "experience_text": section(text, {"experience","work experience","employment"}),
        "education_text": section(text, {"education"}),
        "raw_text": text,
    }
