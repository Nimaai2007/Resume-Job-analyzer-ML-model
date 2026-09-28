"""Detect whether a PDF contains extractable text or is scanned/image-based."""

import io
import logging

logger = logging.getLogger(__name__)


def is_scanned_pdf(content: bytes, threshold: int = 50) -> bool:
    """Return True if the PDF appears to be scanned (very little extractable text).

    Parameters
    ----------
    content : bytes
        Raw PDF file content.
    threshold : int
        Minimum characters of extracted text to consider the PDF text-based.
    """
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        total_text = ""
        for page in reader.pages:
            page_text = page.extract_text() or ""
            total_text += page_text
            if len(total_text.strip()) >= threshold:
                return False
        return len(total_text.strip()) < threshold
    except Exception as exc:
        logger.warning("PDF scan detection failed: %s", exc)
        return True


def is_image_file(filename: str) -> bool:
    """Check if a filename refers to a supported image format."""
    return filename.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp"))
