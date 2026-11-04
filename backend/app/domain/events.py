"""Domain event definitions."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class DomainEvent:
    """Base domain event."""

    occurred_at: datetime


@dataclass(frozen=True)
class CameraStatusChanged(DomainEvent):
    status: str
    source: str
    message: str | None = None


@dataclass(frozen=True)
class BoardChanged(DomainEvent):
    pass_id: str
    line_count: int
