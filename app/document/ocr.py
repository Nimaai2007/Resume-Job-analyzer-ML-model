"""OCR support for scanned documents and images using Tesseract."""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

_TESSERACT_AVAILABLE: Optional[bool] = None


def is_ocr_available() -> bool:
    """Check if Tesseract OCR is available on the system."""
    global _TESSERACT_AVAILABLE
    if _TESSERACT_AVAILABLE is not None:
        return _TESSERACT_AVAILABLE
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        _TESSERACT_AVAILABLE = True
    except Exception:
        _TESSERACT_AVAILABLE = False
    return _TESSERACT_AVAILABLE


def ocr_image_bytes(image_bytes: bytes, lang: str = "eng") -> str:
    """Run OCR on raw image bytes and return extracted text.

    Parameters
    ----------
    image_bytes : bytes
        Raw image data (PNG, JPEG, etc.).
    lang : str
        Tesseract language code.

    Returns
    -------
    str
        Extracted text, or empty string on failure.
    """
    if not is_ocr_available():
        logger.warning("Tesseract OCR is not available — skipping OCR")
        return ""
    try:
        import io

        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(img, lang=lang)
        return text.strip()
    except Exception as exc:
        logger.error("OCR failed: %s", exc)
        return ""


def ocr_image_file(file_content: bytes, lang: str = "eng") -> str:
    """Run OCR directly on an image file's content."""
    return ocr_image_bytes(file_content, lang=lang)
