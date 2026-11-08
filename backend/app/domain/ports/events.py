"""Event publisher port."""

from typing import Protocol

from app.domain.events import DomainEvent


class EventPublisher(Protocol):
    """Thread-safe publisher for domain events."""

    def publish(self, event: DomainEvent) -> None:
        """Publish a domain event asynchronously or in-memory."""
        ...
