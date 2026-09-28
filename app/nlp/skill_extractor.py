"""Skill extraction using a configurable skill dictionary.

Loads skill definitions from data/dictionaries/skills.json and
normalizes aliases to canonical skill names.
"""

import json
import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SKILL_DICT: Optional[dict[str, list[str]]] = None
_ALIAS_MAP: Optional[dict[str, str]] = None


def _load_skill_dictionary() -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load skill dictionary and build alias-to-canonical mapping."""
    dict_path = Path(__file__).resolve().parent.parent.parent / "data" / "dictionaries" / "skills.json"

    if not dict_path.exists():
        logger.warning("Skill dictionary not found at %s — using built-in fallback", dict_path)
        return {}, {}

    try:
        with open(dict_path, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        logger.error("Failed to load skill dictionary: %s", exc)
        return {}, {}

    skill_dict: dict[str, list[str]] = {}
    alias_map: dict[str, str] = {}

    for canonical, aliases in raw.items():
        canonical_lower = canonical.lower().strip()
        skill_dict[canonical_lower] = [a.lower().strip() for a in aliases]
        # Map each alias to the canonical name
        for alias in aliases:
            alias_map[alias.lower().strip()] = canonical_lower
        # Also map canonical to itself
        alias_map[canonical_lower] = canonical_lower

    return skill_dict, alias_map


def get_skill_dictionary() -> dict[str, list[str]]:
    """Return the skill dictionary (cached after first load)."""
    global _SKILL_DICT, _ALIAS_MAP
    if _SKILL_DICT is None:
        _SKILL_DICT, _ALIAS_MAP = _load_skill_dictionary()
    return _SKILL_DICT


def get_alias_map() -> dict[str, str]:
    """Return the alias-to-canonical mapping (cached after first load)."""
    global _SKILL_DICT, _ALIAS_MAP
    if _ALIAS_MAP is None:
        _SKILL_DICT, _ALIAS_MAP = _load_skill_dictionary()
    return _ALIAS_MAP


def normalize_skill(skill: str) -> str:
    """Normalize a skill name to its canonical form.

    Examples:
        ML -> machine learning
        k8s -> kubernetes
        js -> javascript
    """
    alias_map = get_alias_map()
    normalized = skill.lower().strip()
    # Remove common punctuation variants
    normalized = re.sub(r"[-_]", " ", normalized).strip()
    return alias_map.get(normalized, normalized)


def extract_skills(text: str) -> list[str]:
    """Extract skills from text using the skill dictionary.

    Searches for all known aliases in the text and returns
    their canonical skill names (deduplicated and sorted).
    """
    skill_dict = get_skill_dictionary()
    text_lower = text.lower()
    found: set[str] = set()

    for canonical, aliases in skill_dict.items():
        for alias in aliases:
            # Use word boundary matching to avoid partial matches
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pattern, text_lower):
                found.add(canonical)
                break  # No need to check other aliases for same skill

    return sorted(found)


def extract_skills_from_list(skill_strings: list[str]) -> list[str]:
    """Normalize a list of skill strings to canonical names."""
    seen: set[str] = set()
    result: list[str] = []
    for s in skill_strings:
        canonical = normalize_skill(s)
        if canonical and canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result
