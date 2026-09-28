"""spaCy-based Named Entity Recognition for resumes.

Extracts PERSON, ORG, GPE, LOC, DATE, PRODUCT entities.
Falls back gracefully if spaCy is not installed.
"""

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_NLP_MODEL = None
_SPACY_AVAILABLE: Optional[bool] = None


def is_spacy_available() -> bool:
    """Check if spaCy and a language model are available."""
    global _SPACY_AVAILABLE
    if _SPACY_AVAILABLE is not None:
        return _SPACY_AVAILABLE
    try:
        import spacy

        spacy.load("en_core_web_sm")
        _SPACY_AVAILABLE = True
    except Exception:
        _SPACY_AVAILABLE = False
    return _SPACY_AVAILABLE


def _get_nlp():
    """Load and cache the spaCy language model."""
    global _NLP_MODEL
    if _NLP_MODEL is None:
        try:
            import spacy

            _NLP_MODEL = spacy.load("en_core_web_sm")
        except Exception as exc:
            logger.warning("Could not load spaCy model: %s", exc)
            return None
    return _NLP_MODEL


def extract_entities(text: str, max_length: int = 100000) -> dict[str, list[str]]:
    """Extract named entities from text using spaCy.

    Parameters
    ----------
    text : str
        Input text to analyze.
    max_length : int
        Maximum text length to process (truncated if exceeded).

    Returns
    -------
    dict
        Dictionary with entity types as keys and lists of entity texts as values.
        Keys: persons, organizations, locations, dates, products
    """
    nlp = _get_nlp()
    if nlp is None:
        logger.info("spaCy not available — skipping NER extraction")
        return {
            "persons": [],
            "organizations": [],
            "locations": [],
            "dates": [],
            "products": [],
        }

    # Truncate to avoid memory issues
    if len(text) > max_length:
        text = text[:max_length]

    try:
        doc = nlp(text)
    except Exception as exc:
        logger.error("spaCy NER failed: %s", exc)
        return {
            "persons": [],
            "organizations": [],
            "locations": [],
            "dates": [],
            "products": [],
        }

    entities: dict[str, set[str]] = {
        "persons": set(),
        "organizations": set(),
        "locations": set(),
        "dates": set(),
        "products": set(),
    }

    for ent in doc.ents:
        ent_text = ent.text.strip()
        if len(ent_text) < 2:
            continue

        if ent.label_ == "PERSON":
            entities["persons"].add(ent_text)
        elif ent.label_ == "ORG":
            entities["organizations"].add(ent_text)
        elif ent.label_ in ("GPE", "LOC"):
            entities["locations"].add(ent_text)
        elif ent.label_ == "DATE":
            entities["dates"].add(ent_text)
        elif ent.label_ == "PRODUCT":
            entities["products"].add(ent_text)

    return {k: sorted(v) for k, v in entities.items()}


def extract_job_titles_from_ner(text: str) -> list[str]:
    """Use NER + heuristics to find possible job titles in text.

    This is supplementary to regex-based extraction.
    """
    # Common job title patterns
    import re

    title_patterns = [
        r"(?:worked as|position of|role of|title:?)\s+([A-Za-z\s]+(?:Engineer|Developer|Analyst|Scientist|Manager|Lead|Architect|Designer|Consultant|Administrator|Director))",
        r"((?:Senior|Junior|Lead|Staff|Principal)\s+[A-Za-z\s]+(?:Engineer|Developer|Analyst|Scientist))",
        r"((?:Data|Software|Machine Learning|ML|AI|Cloud|DevOps|Backend|Frontend|Full Stack|QA|Security)\s+(?:Engineer|Developer|Analyst|Scientist|Architect))",
    ]

    titles: set[str] = set()
    for pattern in title_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            title = match.group(1).strip()
            if 3 < len(title) < 60:
                titles.add(title.title())

    return sorted(titles)
