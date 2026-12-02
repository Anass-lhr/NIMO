"""OpenCV MP4 video recorder for classroom séances."""

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from app.domain.errors import CameraError

logger = logging.getLogger(__name__)


class OpenCvVideoRecorder:
    """Implements VideoRecorder port by recording camera frames into an MP4 file."""

    def __init__(self, camera: Any, output_dir: Path, fps: int = 15):
        self._camera = camera
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._fps = max(1, int(fps))

        self._lock = threading.Lock()
        self._recording = False
        self._seance_id: int | None = None
        self._current_path: Path | None = None
        self._started_at: datetime | None = None
        self._thread: threading.Thread | None = None

    def start_recording(self, seance_id: int) -> str:
        with self._lock:
            if self._recording:
                if self._seance_id == seance_id and self._current_path is not None:
                    return str(self._current_path)
                raise CameraError("Un enregistrement vidéo est déjà en cours")

        sample = self._camera.latest_bgr() if hasattr(self._camera, "latest_bgr") else None
        if sample is None:
            raise CameraError("Caméra non connectée : impossible de démarrer l'enregistrement")

        h, w = sample.shape[:2]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._output_dir / f"seance_{seance_id}_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(self._fps), (w, h))
        if not writer.isOpened():
            raise CameraError("Impossible d'initialiser l'encodeur vidéo MP4")

        with self._lock:
            self._recording = True
            self._seance_id = seance_id
            self._current_path = out_path
            self._started_at = datetime.now()

        self._thread = threading.Thread(
            target=self._record_loop,
            args=(writer, w, h),
            name=f"VideoRecorder-{seance_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Started video recording for seance %d -> %s", seance_id, out_path)
        return str(out_path)

    def stop_recording(self) -> str | None:
        with self._lock:
            if not self._recording:
                return str(self._current_path) if self._current_path else None
            self._recording = False
            thread = self._thread
            saved = str(self._current_path) if self._current_path else None

        if thread and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._seance_id = None
            self._started_at = None
        logger.info("Stopped video recording -> %s", saved)
        return saved

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "recording": self._recording,
                "seance_id": self._seance_id,
                "video_path": str(self._current_path) if self._current_path else None,
                "started_at": self._started_at.isoformat() if self._started_at else None,
            }

    def _record_loop(self, writer: cv2.VideoWriter, width: int, height: int) -> None:
        interval = 1.0 / self._fps
        try:
            while True:
                with self._lock:
                    if not self._recording:
                        break
                t0 = time.perf_counter()
                frame = self._camera.latest_bgr() if hasattr(self._camera, "latest_bgr") else None
                if frame is not None:
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    writer.write(frame)
                elapsed = time.perf_counter() - t0
                sleep_s = interval - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            writer.release()
