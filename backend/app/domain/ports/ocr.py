"""OCR Engine port (interface)."""

from typing import Protocol

from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.ocr import OcrResult


class OcrEngine(Protocol):
    """Port for OCR implementations (Vision LLM, PaddleOCR, Tesseract, Fake)."""

    def read(self, image: BoardImage) -> OcrResult:
        """Transcribe a rectified whiteboard image into lines of text and formulas.

        Raises:
            OcrUnavailableError: If the OCR service or model cannot be reached.
            OcrParseError: If the OCR output cannot be parsed into structured lines.
        """
        ...
