"""Unified document reader — dispatches to appropriate reader based on file type.

Supports: PDF, DOCX, TXT, PNG, JPG/JPEG
Automatically detects scanned PDFs and applies OCR when available.
"""

import logging

from app.document.detector import is_image_file, is_scanned_pdf
from app.document.docx_reader import extract_text_from_docx
from app.document.ocr import is_ocr_available, ocr_image_bytes, ocr_image_file
from app.document.pdf_reader import extract_text_from_pdf, pdf_to_images

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


def get_extension(filename: str) -> str:
    """Extract lowercase file extension."""
    dot_idx = filename.rfind(".")
    if dot_idx == -1:
        return ""
    return filename[dot_idx:].lower()


def read_document(filename: str, content: bytes) -> str:
    """Read a document and return extracted raw text.

    Parameters
    ----------
    filename : str
        Original filename (used for extension detection).
    content : bytes
        Raw file content.

    Returns
    -------
    str
        Extracted text.

    Raises
    ------
    ValueError
        If the file type is unsupported.
    """
    ext = get_extension(filename)

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    logger.info("Document received: %s", ext)

    # Plain text
    if ext == ".txt":
        logger.info("Extracting text from TXT")
        return content.decode("utf-8", errors="ignore")

    # DOCX
    if ext == ".docx":
        logger.info("Extracting text from DOCX")
        return extract_text_from_docx(content)

    # Image files → OCR
    if is_image_file(filename):
        logger.info("Image file detected — applying OCR")
        if not is_ocr_available():
            raise ValueError(
                "OCR is required for image files but Tesseract is not installed. "
                "Install Tesseract OCR to process image-based resumes."
            )
        return ocr_image_file(content)

    # PDF — detect scanned vs text-based
    if ext == ".pdf":
        if is_scanned_pdf(content):
            logger.info("Scanned PDF detected — applying OCR")
            if not is_ocr_available():
                # Still try text extraction as fallback
                text = extract_text_from_pdf(content)
                if text.strip():
                    logger.info("OCR unavailable but got some text from PDF")
                    return text
                raise ValueError(
                    "This PDF appears to be scanned but Tesseract OCR is not installed. "
                    "Install Tesseract OCR to process scanned PDFs."
                )
            # Convert pages to images and OCR each
            images = pdf_to_images(content)
            if not images:
                # Fallback: try direct text extraction
                text = extract_text_from_pdf(content)
                if text.strip():
                    return text
                raise ValueError(
                    "Could not extract text from scanned PDF. "
                    "Install PyMuPDF (fitz) for scanned PDF support."
                )
            pages = []
            for i, img_bytes in enumerate(images):
                page_text = ocr_image_bytes(img_bytes)
                pages.append(page_text)
                logger.info("OCR page %d: %d characters", i + 1, len(page_text))
            return "\n".join(pages)
        else:
            logger.info("Text-based PDF — extracting text directly")
            return extract_text_from_pdf(content)

    raise ValueError(f"Unsupported file type: {ext}")
