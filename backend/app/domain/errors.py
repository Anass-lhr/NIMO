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


class AuthenticationError(DomainError):
    """Raised when user credentials or session tokens are invalid."""


class AuthorizationError(DomainError):
    """Raised when a user lacks permission for an operation."""


class UserAlreadyExistsError(DomainError):
    """Raised when creating a user with a duplicate email or matricule."""


class ValidationError(DomainError):
    """Raised when domain entity validation fails."""
