"""DOCX text extraction."""

import io
import logging

logger = logging.getLogger(__name__)


def extract_text_from_docx(content: bytes) -> str:
    """Extract text from a DOCX document.

    Parameters
    ----------
    content : bytes
        Raw DOCX file content.

    Returns
    -------
    str
        Extracted text from all paragraphs.
    """
    try:
        from docx import Document

        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    except Exception as exc:
        logger.error("DOCX extraction failed: %s", exc)
        return ""
