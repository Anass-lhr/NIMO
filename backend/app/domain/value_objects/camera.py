"""Camera status value objects."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class CameraState(StrEnum):
    CONNECTED = "CONNECTED"
    RECONNECTING = "RECONNECTING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class CameraStatus:
    state: CameraState
    source: str
    fps: float
    width: int
    height: int
    last_frame_at: datetime | None = None
    error_message: str | None = None
