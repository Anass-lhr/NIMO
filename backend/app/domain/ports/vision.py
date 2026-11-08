"""Vision ports (interfaces)."""

from typing import Protocol

from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.camera import CameraStatus


class BoardImageStream(Protocol):
    """Port for streaming rectified, stabilized board images ready for OCR."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def next_image(self, timeout: float) -> BoardImage | None: ...
    def set_paused(self, paused: bool) -> None: ...


class LiveFrameProvider(Protocol):
    """Port for streaming raw frames for the UI live view and camera monitoring."""

    def latest_jpeg(self) -> bytes | None: ...
    def status(self) -> CameraStatus: ...
