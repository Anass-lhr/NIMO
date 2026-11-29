"""Integration tests for live PaddleOCR engine execution with real image decoding and math handling."""

from datetime import datetime

import cv2
import numpy as np
import pytest
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.ocr import LineKind
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine


@pytest.fixture(scope="module")
def ocr_engine():
    """Module-scoped PaddleOCR engine to reuse loaded weights across tests."""
    return PaddleOcrEngine(lang="fr")


def test_paddle_ocr_full_pipeline_with_math(ocr_engine):
    # Create synthetic image with title and math formula
    canvas = np.full((320, 900, 3), 255, dtype=np.uint8)

    # Line 1: Title
    cv2.putText(canvas, "MATHEMATIQUES", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    # Line 2: Quadratic equation
    cv2.putText(canvas, "f(x) = x^2 - 4x + 4", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    # Line 3: Discriminant
    cv2.putText(canvas, "Delta = b2 - 4ac", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    _, encoded = cv2.imencode(".jpg", canvas)
    board_img = BoardImage(jpeg_bytes=encoded.tobytes(), width=900, height=320, captured_at=datetime.now())

    result = ocr_engine.read(board_img)

    assert result.engine == "paddleocr (pp-ocr)"
    assert len(result.lines) >= 2
    assert result.duration_s > 0

    # Verify classification and math normalization
    lines_text = [l.text for l in result.lines]
    lines_kinds = [l.kind for l in result.lines]

    assert LineKind.TITLE in lines_kinds
    assert LineKind.FORMULA in lines_kinds

    # Check that x^2 or x^{2} and b^2 or b^{2} are properly extracted
    raw = " ".join(lines_text)
    assert "x^{2}" in raw or "x^2" in raw
    assert "b^{2}" in raw or "b^2" in raw


def test_paddle_ocr_handles_blank_image(ocr_engine):
    # Blank white image
    blank = np.full((200, 400, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", blank)
    board_img = BoardImage(jpeg_bytes=encoded.tobytes(), width=400, height=200, captured_at=datetime.now())

    result = ocr_engine.read(board_img)
    assert result.lines == []
    assert result.raw_text == ""
