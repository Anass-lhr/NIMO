"""Ports for LLM text generation, PDF summary export, and séance video recording."""

from typing import Any, Protocol


class LlmTextClient(Protocol):
    """Port for text generation used by pedagogical agents."""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str: ...


class EmbeddingClient(Protocol):
    """Port for computing dense vector embeddings for text chunks."""

    dimension: int

    def embed(self, text: str) -> list[float]: ...


class PdfExporter(Protocol):
    """Port for exporting a validated summary into a downloadable PDF file."""

    def export_summary(
        self,
        seance_id: int,
        title: str,
        class_label: str,
        markdown_content: str,
    ) -> str: ...


class VideoRecorder(Protocol):
    """Port for recording séance video from the live camera."""

    def start_recording(self, seance_id: int) -> str: ...
    def stop_recording(self) -> str | None: ...
    def status(self) -> dict[str, Any]: ...


class AttachmentExtractor(Protocol):
    """Port for extracting text and optional OCR lines from uploaded images or files."""

    def extract(
        self,
        *,
        filename: str,
        content_type: str,
        data: bytes,
    ) -> tuple[str, list[Any] | None]: ...
