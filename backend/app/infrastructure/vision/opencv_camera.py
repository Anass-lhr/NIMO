"""OpenCV Camera capture engine with auto-reconnection and latest-frame buffering."""

import logging
import socket
import threading
import time
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import cv2
from app.domain.value_objects.camera import CameraState, CameraStatus
from app.infrastructure.vision.usb_tethering import build_usb_camera_candidates

logger = logging.getLogger(__name__)

_USB_MODES = {"usb_tethering", "usb", "auto"}


class OpenCvCamera:
    """Acquires frames from a camera (USB index or IP/RTSP/HTTP stream) in a background thread.

    Maintains a 1-frame buffer to guarantee zero stream latency and automatically
    reconnects if the connection drops. Implements LiveFrameProvider.
    """

    def __init__(
        self,
        source: str | int = "usb_tethering",
        target_fps: int = 30,
        reconnect_delay_s: float = 2.0,
        max_reconnect_delay_s: float = 10.0,
        fallback_source: str | None = None,
        usb_port: int = 8080,
        usb_path: str = "/video",
    ):
        self._source = source
        self._configured_source: str = str(source)
        self._fallback_source: str | None = (fallback_source or "").strip() or None
        self._usb_port = int(usb_port)
        self._usb_path = usb_path or "/video"
        self._resolved_source: str = str(source)
        self._connection_mode: str = (
            "usb_tethering" if str(source).strip().lower() in _USB_MODES else "direct"
        )
        self._source_generation: int = 0

        self._target_fps = target_fps
        self._reconnect_delay_s = reconnect_delay_s
        self._max_reconnect_delay_s = max_reconnect_delay_s
        self._connect_timeout_s: float = 1.5

        self._lock = threading.Lock()
        self._latest_bgr: cv2.typing.MatLike | None = None
        self._latest_jpeg: bytes | None = None
        self._state: CameraState = CameraState.STOPPED
        self._fps: float = 0.0
        self._width: int = 0
        self._height: int = 0
        self._last_frame_at: datetime | None = None
        self._error_message: str | None = None

        self._running = False
        self._thread: threading.Thread | None = None
        self._wake_event = threading.Event()

    def start(self) -> None:
        """Start the background capture thread (idempotent)."""
        with self._lock:
            if self._running:
                self._wake_event.set()
                return
            self._running = True
            self._state = CameraState.RECONNECTING
            self._error_message = None
            self._wake_event.clear()

        self._thread = threading.Thread(
            target=self._capture_loop, name="OpenCvCameraThread", daemon=True
        )
        self._thread.start()
        logger.info(f"OpenCvCamera thread started for source: {self._source}")

    def retry_now(self) -> None:
        """Start capture if stopped, or wake the reconnect loop immediately."""
        with self._lock:
            running = self._running
        if not running:
            self.start()
            return
        self._wake_event.set()

    def stop(self) -> None:
        """Stop the background capture thread and release the camera."""
        with self._lock:
            self._running = False
            self._state = CameraState.STOPPED
            self._wake_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("OpenCvCamera stopped.")

    def latest_jpeg(self) -> bytes | None:
        """Return the latest available JPEG frame bytes."""
        with self._lock:
            return self._latest_jpeg

    def latest_bgr(self) -> cv2.typing.MatLike | None:
        """Return a copy of the latest raw BGR frame."""
        with self._lock:
            if self._latest_bgr is not None:
                return self._latest_bgr.copy()
            return None

    def set_source(self, source: str, fallback_source: str | None = None) -> None:
        """Switch active camera source (e.g. 'usb_tethering' vs Wi-Fi URL) and reconnect."""
        clean_src = str(source or "").strip() or "usb_tethering"
        with self._lock:
            self._source = clean_src
            self._configured_source = clean_src
            if fallback_source is not None:
                self._fallback_source = fallback_source.strip() or None
            self._connection_mode = (
                "usb_tethering" if clean_src.lower() in _USB_MODES else "direct"
            )
            self._resolved_source = clean_src
            self._source_generation += 1
            self._error_message = None
            running = self._running
            self._wake_event.set()
        if not running:
            self.start()

    def connection_info(self) -> dict[str, Any]:
        """Return configured camera mode, fallback source, and active resolved target."""
        with self._lock:
            return {
                "configured_source": self._configured_source,
                "resolved_source": self._resolved_source,
                "fallback_source": self._fallback_source,
                "mode": self._connection_mode,
                "usb_port": self._usb_port,
                "usb_path": self._usb_path,
            }

    def status(self) -> CameraStatus:
        """Return current camera health and connectivity status."""
        with self._lock:
            return CameraStatus(
                state=self._state,
                source=self._resolved_source,
                fps=self._fps,
                width=self._width,
                height=self._height,
                last_frame_at=self._last_frame_at,
                error_message=self._error_message,
            )

    def _is_network_source_reachable(self, src: str, timeout_s: float | None = None) -> bool:
        """Fast TCP reachability check so offline IP cameras fail fast instead of blocking."""
        lower = src.lower()
        if not lower.startswith(("http://", "https://", "rtsp://")):
            return True
        parsed = urlparse(src)
        host = parsed.hostname
        if not host:
            return False
        default_port = 443 if parsed.scheme.lower() == "https" else 554 if parsed.scheme.lower() == "rtsp" else 80
        port = parsed.port or default_port
        wait_s = self._connect_timeout_s if timeout_s is None else float(timeout_s)
        try:
            with socket.create_connection((host, port), timeout=wait_s):
                return True
        except OSError:
            return False

    def _try_open_single(self, raw_src: str | int, timeout_s: float | None = None) -> cv2.VideoCapture | None:
        src: str | int = raw_src
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
        else:
            if not self._is_network_source_reachable(src, timeout_s=timeout_s):
                return None
            cap = cv2.VideoCapture(src)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        return None

    def _open_capture(self) -> tuple[cv2.VideoCapture | None, str, str]:
        with self._lock:
            src = self._source
            fallback = self._fallback_source
            usb_port = self._usb_port
            usb_path = self._usb_path

        src_str = str(src).strip()
        if src_str.lower() in _USB_MODES:
            for url, mode in build_usb_camera_candidates(port=usb_port, path=usb_path):
                wait_s = 0.3 if mode == "adb_usb" else 1.0
                cap = self._try_open_single(url, timeout_s=wait_s)
                if cap is not None:
                    return cap, url, mode

            if fallback:
                cap = self._try_open_single(fallback, timeout_s=self._connect_timeout_s)
                if cap is not None:
                    return cap, fallback, "wifi_fallback"

            return None, "usb_tethering", "usb_tethering"

        cap = self._try_open_single(src, timeout_s=self._connect_timeout_s)
        mode = "usb_cam" if (isinstance(src, int) or src_str.isdigit()) else "wifi"
        return cap, src_str, mode

    def _capture_loop(self) -> None:
        backoff = self._reconnect_delay_s
        had_failure = False

        while self._running:
            with self._lock:
                gen = self._source_generation
                src_label = str(self._source)

            logger.info("Attempting to open camera (configured=%s)", src_label)
            cap, resolved_src, mode = self._open_capture()

            with self._lock:
                self._resolved_source = resolved_src
                self._connection_mode = mode

            if cap is None:
                with self._lock:
                    self._state = CameraState.RECONNECTING
                    if mode == "usb_tethering":
                        self._error_message = (
                            "Caméra USB non détectée — branchez le téléphone par câble USB, "
                            "activez « Partage de connexion USB » et démarrez le serveur caméra."
                        )
                    else:
                        self._error_message = f"Caméra non disponible ({resolved_src})"
                if not had_failure:
                    logger.warning("Camera unavailable (%s). Retrying in background...", resolved_src)
                    had_failure = True
                else:
                    logger.debug("Camera still unavailable (%s). Retrying in %.1fs...", resolved_src, backoff)
                self._wake_event.wait(timeout=backoff)
                self._wake_event.clear()
                backoff = min(backoff * 1.5, self._max_reconnect_delay_s)
                continue

            # Connected successfully
            had_failure = False
            backoff = self._reconnect_delay_s
            with self._lock:
                self._state = CameraState.CONNECTED
                self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self._error_message = None
            logger.info("Camera connected successfully via %s: %s (%dx%d)", mode, resolved_src, self._width, self._height)

            frame_times = []
            while self._running:
                with self._lock:
                    if self._source_generation != gen:
                        break
                t0 = time.perf_counter()
                ret, frame = cap.read()

                if not ret or frame is None:
                    logger.warning("Frame read failed. Camera disconnected?")
                    break

                t_read = time.perf_counter()
                frame_times.append(t_read)
                # Keep sliding window for FPS calculation (1 sec)
                while frame_times and frame_times[0] < t_read - 1.0:
                    frame_times.pop(0)

                # Compress to JPEG for streaming
                success, jpeg_bytes = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])

                with self._lock:
                    self._latest_bgr = frame
                    if success:
                        self._latest_jpeg = jpeg_bytes.tobytes()
                    self._fps = float(len(frame_times))
                    self._last_frame_at = datetime.now()

                # Sleep slightly to match target FPS
                elapsed = time.perf_counter() - t0
                sleep_time = (1.0 / self._target_fps) - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            cap.release()
            with self._lock:
                if self._running:
                    self._state = CameraState.RECONNECTING
                    self._error_message = f"Caméra déconnectée ({resolved_src}). Reconnexion..."
            self._wake_event.wait(timeout=1.0)
            self._wake_event.clear()
