"""Application composition root.

Wires concrete adapters to domain ports and provides dependencies to application use cases.
"""

import logging

from app.application.use_cases.read_board_now import ReadBoardNow
from app.config import settings
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine
from app.infrastructure.ocr.vision_llm_ocr import VisionLlmOcr
from app.infrastructure.vision.opencv_camera import OpenCvCamera
from app.presentation.api.sessions import set_read_board_use_case
from app.presentation.api.video import set_frame_provider

logger = logging.getLogger(__name__)


class Container:
    """Dependency injection container (Composition Root)."""

    def __init__(self):
        # 1. Infrastructure Adapters
        self.camera = OpenCvCamera(
            source=settings.CAMERA_SOURCE,
            target_fps=settings.CAMERA_FPS,
        )

        # Select OCR engine: PaddleOCR (local Computer Vision) or Vision LLM
        if settings.OCR_ENGINE.lower() in ("paddleocr", "paddle", "pp-ocr"):
            logger.info("Initializing PaddleOCR engine as primary OCR...")
            self.ocr_engine = PaddleOcrEngine(lang=settings.LANGUAGE)
        else:
            logger.info("Initializing Vision LLM engine as primary OCR...")
            self.ocr_engine = VisionLlmOcr(
                api_key=settings.GEMINI_API_KEY,
                model=settings.LLM_MODEL,
                timeout_s=settings.OCR_TIMEOUT_S,
                max_retries=settings.API_RETRIES,
            )

        # 2. Application Use Cases
        self.read_board_now = ReadBoardNow(
            frame_provider=self.camera,
            ocr_engine=self.ocr_engine,
        )

    def startup(self) -> None:
        """Start background services and wire presentation handlers."""
        logger.info("Initializing NIMO application container...")
        self.camera.start()
        set_frame_provider(self.camera)
        set_read_board_use_case(self.read_board_now)
        logger.info("NIMO application container startup complete.")

    def shutdown(self) -> None:
        """Gracefully release hardware and background workers."""
        logger.info("Shutting down NIMO application container...")
        self.camera.stop()
        logger.info("NIMO container shutdown complete.")


container = Container()
