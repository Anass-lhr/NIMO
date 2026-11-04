"""Domain error definitions."""


class DomainError(Exception):
    """Base class for all domain errors."""


class OcrUnavailableError(DomainError):
    """Raised when the OCR engine is offline, unconfigured, or unreachable."""


class OcrParseError(DomainError):
    """Raised when the OCR engine returns an unparseable or corrupted response."""


class LlmError(DomainError):
    """Raised when an LLM service request fails."""


class CameraError(DomainError):
    """Raised when camera connection or reading fails."""
