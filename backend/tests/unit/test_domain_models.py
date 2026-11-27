"""Unit tests for domain value objects and entities."""

from datetime import datetime

from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.camera import CameraState, CameraStatus
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult


def test_board_image_creation():
    img = BoardImage(
        jpeg_bytes=b"\xff\xd8\xff\xe0test_jpeg",
        captured_at=datetime.now(),
        width=1920,
        height=1080,
        change_ratio=0.015,
    )
    assert img.width == 1920
    assert img.height == 1080
    assert img.byte_count > 0


def test_ocr_line_and_result():
    line1 = OcrLine(text="Chapitre 1: Introduction", order_index=0, kind=LineKind.TITLE)
    line2 = OcrLine(
        text="f(x) = \\int_0^1 x^2 dx",
        order_index=1,
        kind=LineKind.FORMULA,
        confidence=Confidence.HIGH,
    )

    res = OcrResult(
        lines=[line1, line2],
        raw_text="Chapitre 1: Introduction\nf(x) = \\int_0^1 x^2 dx",
        engine="vision_llm",
        duration_s=1.2,
    )

    assert len(res.lines) == 2
    assert res.lines[0].kind == LineKind.TITLE
    assert res.lines[1].kind == LineKind.FORMULA
    assert res.engine == "vision_llm"


def test_camera_status():
    status = CameraStatus(
        state=CameraState.CONNECTED,
        source="0",
        fps=30.0,
        width=1920,
        height=1080,
    )
    assert status.state == CameraState.CONNECTED
    assert status.fps == 30.0
