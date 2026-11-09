"""Data Transfer Objects (DTOs) returned by application use cases."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class OcrLineDTO:
    text: str
    order_index: int
    kind: str
    confidence: str


@dataclass(frozen=True)
class OcrResultDTO:
    lines: list[OcrLineDTO]
    engine: str
    duration_s: float
    captured_at: datetime | None
    raw_text: str = ""
