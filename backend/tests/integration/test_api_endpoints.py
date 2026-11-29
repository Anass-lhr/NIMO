"""Integration tests for NIMO API endpoints."""

from datetime import datetime

import pytest
from app.application.use_cases.read_board_now import ReadBoardNow
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.camera import CameraState, CameraStatus
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult
from app.main import app
from app.presentation.api.sessions import set_read_board_use_case
from app.presentation.api.video import set_frame_provider
from httpx import ASGITransport, AsyncClient


class MockFrameProvider:
    def latest_jpeg(self) -> bytes | None:
        return b"\xff\xd8\xff\xe0mock_jpeg_content"

    def status(self) -> CameraStatus:
        return CameraStatus(
            state=CameraState.CONNECTED,
            source="http://mock-cam/video",
            fps=28.5,
            width=1920,
            height=1080,
            last_frame_at=datetime.now(),
        )


class MockOcrEngine:
    def read(self, image: BoardImage) -> OcrResult:
        lines = [
            OcrLine(text="ANALYSE NUMERIQUE", order_index=0, kind=LineKind.TITLE, confidence=Confidence.HIGH),
            OcrLine(text="f(x) = x^{2} + 2x + 1", order_index=1, kind=LineKind.FORMULA, confidence=Confidence.HIGH),
            OcrLine(text="NIMO: resume", order_index=2, kind=LineKind.TEXT, confidence=Confidence.HIGH),
        ]
        return OcrResult(
            lines=lines,
            raw_text="\n".join(l.text for l in lines),
            engine="paddleocr (pp-ocr)",
            duration_s=0.25,
            created_at=datetime.now(),
        )


@pytest.fixture(autouse=True)
def setup_api_dependencies():
    """Wire mock providers for API integration tests."""
    mock_cam = MockFrameProvider()
    mock_ocr = MockOcrEngine()
    use_case = ReadBoardNow(frame_provider=mock_cam, ocr_engine=mock_ocr)

    set_frame_provider(mock_cam)
    set_read_board_use_case(use_case)
    yield


@pytest.mark.asyncio
async def test_api_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/health")

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "NIMO" in data["app"]
    assert "ocr_engine" in data


@pytest.mark.asyncio
async def test_api_video_status_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/video/status")

    assert res.status_code == 200
    data = res.json()
    assert data["state"] == "CONNECTED"
    assert data["width"] == 1920
    assert data["height"] == 1080
    assert data["fps"] > 0


@pytest.mark.asyncio
async def test_api_ocr_now_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions/current/ocr-now")

    assert res.status_code == 200
    data = res.json()
    assert len(data["lines"]) == 3
    assert "raw_text" in data
    assert "ANALYSE NUMERIQUE" in data["raw_text"]
    assert data["engine"] == "paddleocr (pp-ocr)"
    assert data["duration_s"] == 0.25

    # Check line kinds and math formula detection
    titles = [l for l in data["lines"] if l["kind"] == "title"]
    formulas = [l for l in data["lines"] if l["kind"] == "formula"]

    assert len(titles) == 1
    assert titles[0]["text"] == "ANALYSE NUMERIQUE"

    assert len(formulas) == 1
    assert "x^{2}" in formulas[0]["text"]


@pytest.mark.asyncio
async def test_static_frontend_mount():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/")

    # If frontend/dist is built, root should serve index.html with 200
    assert res.status_code == 200
    assert "<html" in res.text.lower() or "<!doctype html" in res.text.lower()
