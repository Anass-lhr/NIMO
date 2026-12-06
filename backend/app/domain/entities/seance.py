"""Séance, chat message, and multi-agent run result domain entities."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Seance:
    """Represents a live teaching session linked to a class and teacher."""

    id: int | None
    title: str
    class_id: int
    teacher_id: int
    status: str = "active"
    board_transcript: str = ""
    summary_markdown: str | None = None
    summary_pdf_path: str | None = None
    video_path: str | None = None
    published_to_students: bool = False
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        self.title = (self.title or "").strip() or "Séance de cours"


@dataclass
class SeanceMessage:
    """Single message view reconstructed from vector memory entries."""

    id: int | None
    seance_id: int
    sender: str  # "teacher" | "assistant" | "board_command"
    content: str
    agent_name: str | None = None
    created_at: datetime | None = None


@dataclass
class VectorMemoryItem:
    """Embedded board extraction or agent interaction stored in the vector database."""

    id: int | None
    seance_id: int
    class_id: int
    source_type: str  # "board_extract" | "board_chunk" | "teacher_message" | "teacher_reply" | "student_message" | "board_command" | "agent_reply"
    content: str
    embedding: list[float] = field(default_factory=list)
    agent_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None


@dataclass
class AgentRunResult:
    """Structured result from the multi-agent orchestrator."""

    agent_name: str
    reply: str
    steps: list[dict[str, str]] = field(default_factory=list)
    summary_markdown: str | None = None
    style_feedback: str | None = None
    qa_notes: str | None = None
