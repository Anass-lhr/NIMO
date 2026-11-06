"""Board image value object."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class BoardImage:
    """An immutable rectified board image snapshot, ready for OCR."""

    jpeg_bytes: bytes
    captured_at: datetime
    width: int
    height: int
    change_ratio: float = 0.0

    @property
    def byte_count(self) -> int:
        return len(self.jpeg_bytes)
