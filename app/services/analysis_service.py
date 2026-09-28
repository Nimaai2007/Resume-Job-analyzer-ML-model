"""Analysis service — orchestrates document reading → NLP → profile building."""

import logging
from typing import Any

from app.document.reader import read_document
from app.nlp.profile_builder import build_profile

logger = logging.getLogger(__name__)


async def analyze_resume(filename: str, content: bytes) -> dict[str, Any]:
    """Full analysis pipeline: document → text → NLP → profile.

    Parameters
    ----------
    filename : str
        Original filename.
    content : bytes
        Raw file content.

    Returns
    -------
    dict
        Structured candidate profile.

    Raises
    ------
    ValueError
        If the document cannot be processed.
    """
    logger.info("Starting resume analysis")

    # Step 1: Document reading (with OCR if needed)
    logger.info("Reading document")
    raw_text = read_document(filename, content)

    if len(raw_text.strip()) < 50:
        raise ValueError(
            "Could not extract enough text from the document. "
            "The file may be corrupted, password-protected, or contain only images "
            "without OCR support installed."
        )

    # Step 2: NLP extraction + profile building
    logger.info("Extracting information")
    profile = build_profile(raw_text)

    logger.info("Analysis complete")
    return profile
