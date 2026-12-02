"""OpenCV motion- and change-gated board stream for automatic real-time OCR."""

import logging
import queue
import threading
import time
from datetime import datetime
from typing import Any

import cv2
import numpy as np
from app.domain.value_objects.board_image import BoardImage

logger = logging.getLogger(__name__)


class OpenCvBoardStream:
    """Watches a camera frame provider and emits BoardImage snapshots automatically.

    Implements the BoardImageStream port. A frame is emitted only when:
    1. Consecutive samples show low frame-to-frame motion (no moving hand/teacher).
    2. A cooldown interval has elapsed since the previous emission.
    3. The stable board visibly differs from the last emitted board (or heartbeat is due).
    """

    def __init__(
        self,
        camera: Any,
        vision_fps: int = 3,
        motion_ratio_max: float = 0.012,
        stable_samples: int = 5,
        change_ratio_min: float = 0.008,
        min_interval_s: float = 4.0,
        heartbeat_s: float = 120.0,
        max_output_side: int = 1600,
        pixel_diff_threshold: int = 25,
        start_paused: bool = False,
    ):
        self._camera = camera
        self._vision_fps = max(1, int(vision_fps))
        self._motion_ratio_max = float(motion_ratio_max)
        self._stable_samples = max(1, int(stable_samples))
        self._change_ratio_min = float(change_ratio_min)
        self._min_interval_s = float(min_interval_s)
        self._heartbeat_s = float(heartbeat_s)
        self._max_output_side = int(max_output_side)
        self._pixel_diff_threshold = int(pixel_diff_threshold)

        self._lock = threading.Lock()
        self._paused = bool(start_paused)
        self._watcher_state = "paused" if start_paused else "waiting_camera"
        self._running = False
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[BoardImage] = queue.Queue(maxsize=1)

        self._prev_gray: np.ndarray | None = None
        self._last_emitted_gray: np.ndarray | None = None
        self._last_emit_mono: float | None = None
        self._stable_count: int = 0

    def start(self) -> None:
        """Start the background watcher thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._watcher_state = "paused" if self._paused else "waiting_camera"

        self._thread = threading.Thread(
            target=self._watch_loop, name="OpenCvBoardStreamThread", daemon=True
        )
        self._thread.start()
        logger.info(
            "OpenCvBoardStream started (fps=%d, stable_samples=%d, change_min=%.4f, min_interval=%.1fs)",
            self._vision_fps,
            self._stable_samples,
            self._change_ratio_min,
            self._min_interval_s,
        )

    def stop(self) -> None:
        """Stop the background watcher thread."""
        with self._lock:
            self._running = False
            self._watcher_state = "stopped"

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("OpenCvBoardStream stopped.")

    def next_image(self, timeout: float) -> BoardImage | None:
        """Return the next stabilized BoardImage or None if timeout expires."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def set_paused(self, paused: bool) -> None:
        """Pause or resume automatic watching."""
        with self._lock:
            self._paused = bool(paused)
            if self._paused:
                self._watcher_state = "paused"
            else:
                self._prev_gray = None
                self._stable_count = 0
                self._watcher_state = "waiting_camera"

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def watcher_state(self) -> str:
        with self._lock:
            return self._watcher_state

    def reset_reference(self) -> None:
        """Reset last emitted reference so the next stable board is emitted immediately."""
        with self._lock:
            self._last_emitted_gray = None
            self._last_emit_mono = None
            self._stable_count = 0

    @staticmethod
    def _to_small_gray(bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _encode_board_image(self, bgr: np.ndarray, change_ratio: float) -> BoardImage | None:
        h, w = bgr.shape[:2]
        max_side = max(h, w)
        frame = bgr
        if self._max_output_side > 0 and max_side > self._max_output_side:
            scale = self._max_output_side / float(max_side)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            frame = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None

        return BoardImage(
            jpeg_bytes=encoded.tobytes(),
            captured_at=datetime.now(),
            width=w,
            height=h,
            change_ratio=min(1.0, max(0.0, float(change_ratio))),
        )

    def _read_bgr_frame(self) -> np.ndarray | None:
        if hasattr(self._camera, "latest_bgr"):
            frame = self._camera.latest_bgr()
            if frame is not None:
                return frame
        if hasattr(self._camera, "latest_jpeg"):
            jpeg = self._camera.latest_jpeg()
            if jpeg:
                arr = np.frombuffer(jpeg, dtype=np.uint8)
                return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return None

    def _enqueue_latest(self, board_image: BoardImage) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(board_image)
        except queue.Full:
            pass

    def _process_single_tick(self, bgr: np.ndarray | None) -> None:
        """Process one observation tick; extracted for deterministic unit testing."""
        with self._lock:
            if self._paused:
                self._watcher_state = "paused"
                return

            if bgr is None:
                self._watcher_state = "waiting_camera"
                self._prev_gray = None
                self._stable_count = 0
                return

            gray = self._to_small_gray(bgr)

            if self._prev_gray is None:
                self._prev_gray = gray
                self._stable_count = 1
                self._watcher_state = "stabilizing"
                if self._stable_count < self._stable_samples:
                    return
            else:
                motion_diff = cv2.absdiff(self._prev_gray, gray)
                motion_ratio = float(np.mean(motion_diff > self._pixel_diff_threshold))
                self._prev_gray = gray

                if motion_ratio > self._motion_ratio_max:
                    self._stable_count = 0
                    self._watcher_state = "motion"
                    return

                self._stable_count += 1
                if self._stable_count < self._stable_samples:
                    self._watcher_state = "stabilizing"
                    return

            now = time.monotonic()
            if self._last_emit_mono is not None and (now - self._last_emit_mono) < self._min_interval_s:
                self._watcher_state = "idle"
                return

            if self._last_emitted_gray is None:
                change_ratio = 1.0
                should_emit = True
            else:
                change_diff = cv2.absdiff(self._last_emitted_gray, gray)
                change_ratio = float(np.mean(change_diff > self._pixel_diff_threshold))
                heartbeat_due = (
                    self._heartbeat_s > 0
                    and self._last_emit_mono is not None
                    and (now - self._last_emit_mono) >= self._heartbeat_s
                )
                should_emit = (change_ratio >= self._change_ratio_min) or heartbeat_due

            if not should_emit:
                self._watcher_state = "idle"
                return

            board_image = self._encode_board_image(bgr, change_ratio)
            if board_image is None:
                return

            self._last_emitted_gray = gray
            self._last_emit_mono = now
            self._watcher_state = "captured"
            self._enqueue_latest(board_image)
            logger.debug(
                "Stabilized board queued for OCR (change_ratio=%.4f, size=%dx%d)",
                change_ratio,
                board_image.width,
                board_image.height,
            )

    def _watch_loop(self) -> None:
        interval = 1.0 / self._vision_fps
        while True:
            with self._lock:
                if not self._running:
                    break
                paused = self._paused

            if paused:
                with self._lock:
                    self._watcher_state = "paused"
                time.sleep(0.15)
                continue

            t0 = time.perf_counter()
            bgr = self._read_bgr_frame()
            self._process_single_tick(bgr)

            if bgr is None:
                time.sleep(0.25)
                continue

            elapsed = time.perf_counter() - t0
            sleep_s = interval - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)
