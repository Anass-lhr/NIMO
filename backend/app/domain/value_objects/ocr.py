"""OCR result value objects."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class LineKind(StrEnum):
    TEXT = "text"
    TITLE = "title"
    FORMULA = "formula"
    LIST_ITEM = "list_item"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class OcrLine:
    """A single detected line or formula on the board."""

    text: str
    order_index: int
    kind: LineKind = LineKind.TEXT
    confidence: Confidence = Confidence.HIGH
    box: tuple[int, int, int, int] | None = None  # (x, y, w, h)


@dataclass(frozen=True)
class OcrResult:
    """The complete result of an OCR pass on a board image."""

    lines: list[OcrLine] = field(default_factory=list)
    raw_text: str = ""
    engine: str = "unknown"
    duration_s: float = 0.0
    pass_id: str = ""
    created_at: datetime | None = None
