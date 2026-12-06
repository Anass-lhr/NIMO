"""Application configuration loaded from environment variables and .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application & Server
    APP_ENV: str = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True
    LANGUAGE: str = "fr"

    # Camera (USB Tethering primary, optional Wi-Fi/URL fallback)
    CAMERA_SOURCE: str = "usb_tethering"
    CAMERA_FALLBACK_SOURCE: str = ""
    CAMERA_USB_PORT: int = 8080
    CAMERA_USB_PATH: str = "/video"
    CAMERA_WIDTH: int = 1920
    CAMERA_HEIGHT: int = 1080
    CAMERA_FPS: int = 30

    # Persistence & Storage
    DATABASE_URL: str = "postgresql+psycopg://postgres:CHANGE_ME@localhost:5432/nimo"
    DATA_DIR: Path = Path("./data")
    STORE_FRAMES: bool = False
    DEBUG_VISION: bool = False

    # Authentication & RBAC
    AUTH_SECRET_KEY: str = "CHANGE_ME_SET_IN_ENV"
    AUTH_TOKEN_EXPIRE_HOURS: int = 24
    DEFAULT_ADMIN_EMAIL: str = "admin@nimo.edu"
    DEFAULT_ADMIN_PASSWORD: str = "CHANGE_ME_SET_IN_ENV"

    # Vision & Gating
    VISION_FPS: int = 3
    MOTION_RATIO_MAX: float = 0.002
    STABLE_SAMPLES: int = 5
    CHANGE_RATIO_MIN: float = 0.008
    OCCLUSION_RATIO: float = 0.05
    OCR_MIN_INTERVAL_S: int = 4
    HEARTBEAT_S: int = 120
    OUTPUT_WIDTH: int = 1600
    OUTPUT_HEIGHT: int = 900

    # Board Memory & Diffing
    SIMILARITY_MATCH: int = 85
    ERASE_AFTER_MISSES: int = 3

    # Instructions & Commands
    COMMAND_COUNTDOWN_S: int = 3
    COMMAND_EXPIRY_S: int = 30

    # Speech & Audio
    TTS_ENGINE: str = "edge_tts"
    TTS_VOICE_FR: str = "fr-FR-HenriNeural"
    TTS_VOICE_EN: str = "en-US-GuyNeural"
    TTS_MAX_CHARS: int = 300

    # OCR & AI
    OCR_ENGINE: str = "vision_llm"
    AUTO_OCR_ENABLED: bool = True
    OCR_TIMEOUT_S: int = 20
    LLM_TIMEOUT_S: int = 30
    API_RETRIES: int = 2
    FALLBACK_AFTER_FAILURES: int = 3

    # Cloud LLM API Keys
    GEMINI_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    LLM_MODEL: str = "gemini-3.1-flash-lite"


settings = Settings()
