"""Unit tests for automatic real-time OCR gating, service pipeline, and VisionLlmOcr."""

import asyncio
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from app.application.pipeline.realtime_ocr import RealtimeOcrService
from app.domain.errors import OcrUnavailableError
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.camera import CameraState, CameraStatus
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult
from app.infrastructure.ocr.vision_llm_ocr import VisionLlmOcr
from app.infrastructure.vision.board_stream import OpenCvBoardStream
from app.infrastructure.vision.opencv_camera import OpenCvCamera
from app.infrastructure.vision.usb_tethering import parse_ipconfig_usb_gateways


class _StubCamera:
    def __init__(self, frame: np.ndarray | None = None):
        self.frame = frame

    def latest_bgr(self) -> np.ndarray | None:
        return self.frame

    def status(self) -> CameraStatus:
        return CameraStatus(
            state=CameraState.CONNECTED,
            source="mock",
            fps=30.0,
            width=640,
            height=360,
            last_frame_at=datetime.now(),
        )


def _blank_board(fill: int = 245) -> np.ndarray:
    return np.full((360, 640, 3), fill, dtype=np.uint8)


def test_board_stream_gates_motion_identical_and_changed_frames():
    cam = _StubCamera(_blank_board(245))
    stream = OpenCvBoardStream(
        camera=cam,
        vision_fps=10,
        motion_ratio_max=0.01,
        stable_samples=3,
        change_ratio_min=0.008,
        min_interval_s=0.05,
        heartbeat_s=0.0,
    )

    # 1. Rapid motion prevents emission
    for i in range(5):
        frame = _blank_board(245)
        frame[:, i * 80 : (i + 1) * 80] = 20
        stream._process_single_tick(frame)
        assert stream.watcher_state() in ("stabilizing", "motion")
    assert stream.next_image(timeout=0.01) is None

    # 2. Transition from moving frame to stable_frame_1 (1 diff tick + 3 steady ticks)
    stable_frame_1 = _blank_board(245)
    stable_frame_1[50:110, 50:300] = 20
    for _ in range(4):
        stream._process_single_tick(stable_frame_1)
    first_img = stream.next_image(timeout=0.05)
    assert first_img is not None
    assert first_img.change_ratio == 1.0
    assert first_img.width == 640

    # 3. Identical stable frames do NOT re-emit even after cooldown
    import time

    time.sleep(0.07)
    for _ in range(4):
        stream._process_single_tick(stable_frame_1)
    assert stream.next_image(timeout=0.01) is None
    assert stream.watcher_state() == "idle"

    # 4. Drawing new content and stabilizing emits a new BoardImage
    stable_frame_2 = stable_frame_1.copy()
    stable_frame_2[160:240, 80:480] = 15
    for _ in range(4):
        stream._process_single_tick(stable_frame_2)
    second_img = stream.next_image(timeout=0.05)
    assert second_img is not None
    assert second_img.change_ratio >= 0.008


def test_board_stream_paused_does_not_emit():
    cam = _StubCamera(_blank_board(245))
    stream = OpenCvBoardStream(camera=cam, stable_samples=1, start_paused=True)
    stream._process_single_tick(_blank_board(245))
    assert stream.watcher_state() == "paused"
    assert stream.next_image(timeout=0.01) is None


class _FakeBoardStream:
    def __init__(self, items):
        self._items = list(items)
        self._paused = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def next_image(self, timeout: float) -> BoardImage | None:
        if self._paused or not self._items:
            import time

            time.sleep(min(0.02, timeout))
            return None
        return self._items.pop(0)

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def watcher_state(self) -> str:
        return "paused" if self._paused else "idle"


class _FakeOcrEngine:
    def __init__(self, fail_first: bool = False):
        self.calls = 0
        self.fail_first = fail_first

    def read(self, image: BoardImage) -> OcrResult:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise OcrUnavailableError("Temporary API failure")
        return OcrResult(
            lines=[
                OcrLine(
                    text="Cours : Algèbre linéaire",
                    order_index=0,
                    kind=LineKind.TITLE,
                    confidence=Confidence.HIGH,
                ),
                OcrLine(
                    text="$A x = b$",
                    order_index=1,
                    kind=LineKind.FORMULA,
                    confidence=Confidence.HIGH,
                ),
            ],
            raw_text="Cours : Algèbre linéaire\n$A x = b$",
            engine="gemini (mock)",
            duration_s=0.12,
            created_at=datetime.now(),
        )


@pytest.mark.asyncio
async def test_realtime_ocr_service_broadcasts_results_and_recovers():
    img1 = BoardImage(
        jpeg_bytes=b"img1",
        captured_at=datetime.now(),
        width=800,
        height=600,
        change_ratio=1.0,
    )
    img2 = BoardImage(
        jpeg_bytes=b"img2",
        captured_at=datetime.now(),
        width=800,
        height=600,
        change_ratio=0.2,
    )

    stream = _FakeBoardStream([img1, img2])
    engine = _FakeOcrEngine(fail_first=True)
    service = RealtimeOcrService(
        board_stream=stream,
        ocr_engine=engine,
        auto_enabled=True,
        error_backoff_s=0.05,
    )

    loop = asyncio.get_running_loop()
    q = service.subscribe(loop)
    service.start()

    try:
        events = []
        deadline = loop.time() + 3.0
        while loop.time() < deadline:
            remaining = deadline - loop.time()
            try:
                ev = await asyncio.wait_for(q.get(), timeout=remaining)
                events.append(ev)
                if any(e.get("type") == "ocr_result" for e in events):
                    break
            except TimeoutError:
                break

        types = [e["type"] for e in events]
        assert "ocr_error" in types
        assert "ocr_result" in types

        snap = service.get_state_snapshot()
        assert snap["auto_enabled"] is True
        assert snap["last_error"] is None
        assert snap["latest_result"] is not None
        assert snap["latest_result"]["raw_text"] == "Cours : Algèbre linéaire\n$A x = b$"

        paused_snap = service.set_auto_enabled(False)
        assert paused_snap["auto_enabled"] is False
        assert paused_snap["state"] == "paused"
    finally:
        service.unsubscribe(q)
        service.stop()


def test_vision_llm_ocr_parses_clean_raw_text():
    adapter = VisionLlmOcr(api_key=' "test-key" ', model="gemini-3.1-flash-lite")
    assert adapter._api_key == "test-key"

    payload_json = json.dumps(
        {
            "lines": [
                {"text": "Théorème de Bayes", "kind": "title", "confidence": "high"},
                {"text": "Probabilité conditionnelle :", "kind": "text", "confidence": "high"},
                {"text": "$P(A|B) = \\frac{P(B|A)P(A)}{P(B)}$", "kind": "formula", "confidence": "high"},
            ]
        }
    )

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": payload_json}]}}]
    }

    with patch("httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = mock_resp

        img = BoardImage(
            jpeg_bytes=b"\xff\xd8\xff\xe0test",
            captured_at=datetime.now(),
            width=1280,
            height=720,
            change_ratio=1.0,
        )
        result = adapter.read(img)

    assert len(result.lines) == 3
    assert result.lines[0].kind == LineKind.TITLE
    assert result.lines[2].kind == LineKind.FORMULA
    assert result.raw_text == (
        "Théorème de Bayes\n"
        "Probabilité conditionnelle :\n"
        "$P(A|B) = \\frac{P(B|A)P(A)}{P(B)}$"
    )
    assert not result.raw_text.lstrip().startswith("{")


def test_opencv_camera_starts_stopped_and_fails_fast_when_unreachable():
    import time

    cam = OpenCvCamera(
        source="http://127.0.0.1:1/video",
        reconnect_delay_s=5.0,
    )
    assert cam.status().state == CameraState.STOPPED
    assert cam.status().error_message is None

    cam.start()
    try:
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            st = cam.status()
            if st.error_message:
                break
            time.sleep(0.05)

        st = cam.status()
        assert st.state == CameraState.RECONNECTING
        assert st.error_message is not None
    finally:
        t0 = time.monotonic()
        cam.stop()
        elapsed = time.monotonic() - t0

    assert elapsed < 1.5
    assert cam.status().state == CameraState.STOPPED


def test_parse_ipconfig_detects_usb_tethering_gateway_fr_and_en():
    sample_fr = """
Carte réseau sans fil Wi-Fi :
   Description. . . . . . . . . . . . . . : Qualcomm QCA61x4A 802.11ac Wireless Adapter
   Adresse IPv4. . . . . . . . . . . . . .: 192.168.1.100(préféré)
   Passerelle par défaut. . . . . . . . . : 192.168.1.1

Carte Ethernet Ethernet 3 :
   Description. . . . . . . . . . . . . . : Remote NDIS based Internet Sharing Device
   Adresse IPv4. . . . . . . . . . . . . .: 192.168.42.10(préféré)
   Passerelle par défaut. . . . . . . . . : 192.168.42.129
"""
    sample_en = """
Ethernet adapter VMware Network Adapter VMnet8:
   Description . . . . . . . . . . . : VMware Virtual Ethernet Adapter for VMnet8
   IPv4 Address. . . . . . . . . . . : 192.168.47.1
   Default Gateway . . . . . . . . . : 192.168.47.2

Ethernet adapter Ethernet 4:
   Description . . . . . . . . . . . : Android USB Ethernet/RNDIS Gadget
   IPv4 Address. . . . . . . . . . . : 192.168.120.5(Preferred)
   Default Gateway . . . . . . . . . : 192.168.120.1
"""
    assert parse_ipconfig_usb_gateways(sample_fr) == ["192.168.42.129"]
    assert parse_ipconfig_usb_gateways(sample_en) == ["192.168.120.1"]


def test_opencv_camera_usb_tethering_fails_fast_and_switches_source():
    import time

    with patch(
        "app.infrastructure.vision.usb_tethering.detect_usb_tethering_gateways",
        return_value=[],
    ), patch.object(OpenCvCamera, "_is_network_source_reachable", return_value=False):
        cam = OpenCvCamera(source="usb_tethering", reconnect_delay_s=5.0)
        assert cam.connection_info()["mode"] == "usb_tethering"

        cam.start()
        try:
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                st = cam.status()
                if st.error_message:
                    break
                time.sleep(0.05)

            st = cam.status()
            assert st.state == CameraState.RECONNECTING
            assert "USB" in (st.error_message or "")

            cam.set_source("http://127.0.0.1:1/video")
            info = cam.connection_info()
            assert info["configured_source"] == "http://127.0.0.1:1/video"
            assert info["mode"] == "direct"
        finally:
            cam.stop()
