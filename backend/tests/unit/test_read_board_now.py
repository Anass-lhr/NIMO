"""Unit tests for ReadBoardNow application use case."""

from datetime import datetime

import pytest
from app.application.use_cases.read_board_now import ReadBoardNow
from app.domain.errors import CameraError
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.camera import CameraState, CameraStatus
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult


class FakeFrameProvider:
    def __init__(self, jpeg_bytes: bytes | None = b"fake_jpeg"):
        self._jpeg_bytes = jpeg_bytes

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg_bytes

    def status(self) -> CameraStatus:
        return CameraStatus(
            state=CameraState.CONNECTED,
            source="test",
            fps=30.0,
            width=1920,
            height=1080,
            last_frame_at=datetime.now(),
        )


class FakeOcrEngine:
    def __init__(self, lines: list[OcrLine] | None = None):
        self.lines = lines or [
            OcrLine(text="Introduction", order_index=0, kind=LineKind.TITLE),
            OcrLine(text="NIMO: resume", order_index=1, kind=LineKind.TEXT),
            OcrLine(text="x^2 + y^2 = r^2", order_index=2, kind=LineKind.FORMULA, confidence=Confidence.HIGH),
        ]

    def read(self, image: BoardImage) -> OcrResult:
        return OcrResult(
            lines=self.lines,
            raw_text="\n".join(line.text for line in self.lines),
            engine="fake_test_ocr",
            duration_s=0.1,
            created_at=datetime.now(),
        )


def test_read_board_now_successful_execution():
    provider = FakeFrameProvider(b"\xff\xd8\xff\xe0test_frame")
    engine = FakeOcrEngine()
    use_case = ReadBoardNow(frame_provider=provider, ocr_engine=engine)

    result = use_case.execute()

    assert len(result.lines) == 3
    assert result.lines[0].text == "Introduction"
    assert result.lines[0].kind == "title"
    assert result.lines[1].text == "NIMO: resume"
    assert result.lines[2].kind == "formula"
    assert result.engine == "fake_test_ocr"


def test_read_board_now_raises_camera_error_when_no_frame():
    provider = FakeFrameProvider(jpeg_bytes=None)
    engine = FakeOcrEngine()
    use_case = ReadBoardNow(frame_provider=provider, ocr_engine=engine)

    with pytest.raises(CameraError, match="No live camera frame"):
        use_case.execute()
