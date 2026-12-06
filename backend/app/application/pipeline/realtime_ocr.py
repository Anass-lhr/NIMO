"""Realtime automatic OCR pipeline service."""

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from app.application.dto import OcrLineDTO, OcrResultDTO
from app.domain.ports.ocr import OcrEngine
from app.domain.ports.vision import BoardImageStream

logger = logging.getLogger(__name__)


def _safe_put_nowait(q: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
    """Push event into bounded asyncio queue, dropping oldest item if full."""
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(event)
    except asyncio.QueueFull:
        pass


class RealtimeOcrService:
    """Consumes stabilized BoardImage frames and broadcasts live OCR updates to subscribers."""

    def __init__(
        self,
        board_stream: BoardImageStream,
        ocr_engine: OcrEngine,
        auto_enabled: bool = True,
        error_backoff_s: float = 2.0,
        on_ocr_callback: Callable[..., dict[str, Any] | None] | None = None,
    ):
        self._board_stream = board_stream
        self._ocr_engine = ocr_engine
        self._auto_enabled = bool(auto_enabled)
        self._error_backoff_s = float(error_backoff_s)
        self._on_ocr_callback = on_ocr_callback

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._state: str = "watching" if self._auto_enabled else "paused"
        self._latest_result: OcrResultDTO | None = None
        self._last_error: str | None = None
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def set_on_ocr_callback(
        self, callback: Callable[..., dict[str, Any] | None] | None
    ) -> None:
        with self._lock:
            self._on_ocr_callback = callback

    def _invoke_ocr_callback(self, dto: OcrResultDTO) -> None:
        with self._lock:
            cb = self._on_ocr_callback
        if cb is None:
            return
        try:
            try:
                event = cb(dto.raw_text, dto.lines)
            except TypeError:
                event = cb(dto.raw_text)
            if isinstance(event, dict):
                self._broadcast(event)
        except Exception as exc:
            logger.warning("on_ocr_callback failed: %s", exc)

    def start(self) -> None:
        """Start the background OCR consumer and board watcher stream."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._state = "watching" if self._auto_enabled else "paused"

        self._board_stream.set_paused(not self._auto_enabled)
        self._board_stream.start()

        self._thread = threading.Thread(
            target=self._run_loop, name="RealtimeOcrServiceThread", daemon=True
        )
        self._thread.start()
        logger.info("RealtimeOcrService started (auto_enabled=%s)", self._auto_enabled)

    def stop(self) -> None:
        """Stop the OCR consumer and underlying board stream."""
        with self._lock:
            self._running = False

        self._board_stream.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        logger.info("RealtimeOcrService stopped.")

    def set_auto_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable or pause automatic board reading and notify all live subscribers."""
        enabled = bool(enabled)
        with self._lock:
            self._auto_enabled = enabled
            if not enabled:
                self._state = "paused"
            elif self._state == "paused":
                self._state = "watching"

        self._board_stream.set_paused(not enabled)
        snap = self.get_state_snapshot()
        self._broadcast(
            {
                "type": "status",
                "auto_enabled": snap["auto_enabled"],
                "state": snap["state"],
                "watcher_state": snap["watcher_state"],
            }
        )
        return snap

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        """Register an asyncio subscriber queue for live SSE events."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        """Unregister a subscriber queue."""
        with self._lock:
            self._subscribers = [(lp, sub_q) for (lp, sub_q) in self._subscribers if sub_q is not q]

    def notify_manual_result(self, result: OcrResultDTO) -> None:
        """Publish a manual OCR result so live clients stay synchronized."""
        with self._lock:
            self._latest_result = result
            self._last_error = None

        self._broadcast(
            {
                "type": "ocr_result",
                "data": self._serialize_result(result),
            }
        )
        self._invoke_ocr_callback(result)

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return current realtime pipeline state and latest result."""
        watcher_fn = getattr(self._board_stream, "watcher_state", None)
        watcher_state = watcher_fn() if callable(watcher_fn) else self._state

        with self._lock:
            return {
                "auto_enabled": self._auto_enabled,
                "state": self._state,
                "watcher_state": watcher_state,
                "latest_result": (
                    self._serialize_result(self._latest_result)
                    if self._latest_result is not None
                    else None
                ),
                "last_error": self._last_error,
            }

    @staticmethod
    def _serialize_result(dto: OcrResultDTO) -> dict[str, Any]:
        return {
            "status": "success",
            "raw_text": dto.raw_text,
            "lines": [
                {
                    "text": line.text,
                    "order_index": line.order_index,
                    "kind": line.kind,
                    "confidence": line.confidence,
                }
                for line in dto.lines
            ],
            "engine": dto.engine,
            "duration_s": dto.duration_s,
            "captured_at": dto.captured_at.isoformat() if dto.captured_at else None,
        }

    def broadcast_event(self, event: dict[str, Any]) -> None:
        """Public wrapper to publish an application event to SSE subscribers."""
        self._broadcast(event)

    def _broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)

        for loop, q in subscribers:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(_safe_put_nowait, q, event)
            except RuntimeError:
                pass

    def _broadcast_status(self) -> None:
        snap = self.get_state_snapshot()
        self._broadcast(
            {
                "type": "status",
                "auto_enabled": snap["auto_enabled"],
                "state": snap["state"],
                "watcher_state": snap["watcher_state"],
            }
        )

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running:
                    return
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    break

            board_image = self._board_stream.next_image(timeout=0.4)
            if board_image is None:
                continue

            with self._lock:
                if not self._running or not self._auto_enabled:
                    continue
                self._state = "reading"

            self._broadcast_status()

            try:
                now = datetime.now()
                ocr_result = self._ocr_engine.read(board_image)
                dto = OcrResultDTO(
                    lines=[
                        OcrLineDTO(
                            text=line.text,
                            order_index=line.order_index,
                            kind=str(line.kind),
                            confidence=str(line.confidence),
                        )
                        for line in ocr_result.lines
                    ],
                    raw_text=ocr_result.raw_text,
                    engine=ocr_result.engine,
                    duration_s=round(ocr_result.duration_s, 2),
                    captured_at=ocr_result.created_at or now,
                )

                with self._lock:
                    self._latest_result = dto
                    self._last_error = None
                    self._state = "watching" if self._auto_enabled else "paused"

                logger.info(
                    "Auto OCR complete: %d lines in %.2fs (engine=%s)",
                    len(dto.lines),
                    dto.duration_s,
                    dto.engine,
                )
                self._broadcast(
                    {
                        "type": "ocr_result",
                        "data": self._serialize_result(dto),
                    }
                )
                self._broadcast_status()
                self._invoke_ocr_callback(dto)

            except Exception as e:
                logger.warning("Auto OCR pass failed: %s", e)
                with self._lock:
                    self._last_error = str(e)
                    self._state = "watching" if self._auto_enabled else "paused"

                self._broadcast({"type": "ocr_error", "detail": str(e)})
                self._broadcast_status()
                self._sleep_interruptible(self._error_backoff_s)
