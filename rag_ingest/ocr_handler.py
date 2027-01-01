"""OCR for scanned PDF pages. Optional: needs the Tesseract program plus `pip install pytesseract`.

Returns None when OCR is not available, so the pipeline can log the page instead of failing.
"""
from __future__ import annotations

import logging
import shutil
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def ocr_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        import pypdfium2  # noqa: F401
    except ImportError:
        return False
    return True


def ocr_pdf_page(path: Path, page_number: int, scale: float = 2.0, lang: str = "eng") -> str | None:
    """Render one page (1-based) to an image and read it with Tesseract."""
    if not ocr_available():
        return None
    import pypdfium2 as pdfium
    import pytesseract

    pdf = pdfium.PdfDocument(str(path))
    try:
        image = pdf[page_number - 1].render(scale=scale).to_pil()  # scale 2 is about 144 dpi
        return pytesseract.image_to_string(image, lang=lang)
    finally:
        pdf.close()
