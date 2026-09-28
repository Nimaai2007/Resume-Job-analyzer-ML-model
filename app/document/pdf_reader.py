"""PDF text extraction."""

import io
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(content: bytes) -> str:
    """Extract text from a text-based PDF.

    Parameters
    ----------
    content : bytes
        Raw PDF file content.

    Returns
    -------
    str
        Extracted text, possibly empty if the PDF is scanned.
    """
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n".join(pages)
    except Exception as exc:
        logger.error("PDF text extraction failed: %s", exc)
        return ""


def pdf_to_images(content: bytes) -> list[bytes]:
    """Convert PDF pages to PNG images for OCR.

    Uses PyMuPDF (fitz) if available, otherwise returns an empty list.
    """
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=content, filetype="pdf")
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            images.append(pix.tobytes("png"))
        doc.close()
        return images
    except ImportError:
        logger.warning("PyMuPDF not installed — cannot convert PDF pages to images for OCR")
        return []
    except Exception as exc:
        logger.error("PDF to image conversion failed: %s", exc)
        return []
