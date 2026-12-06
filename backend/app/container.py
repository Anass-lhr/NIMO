"""Application composition root.

Wires concrete adapters to domain ports and provides dependencies to application use cases.
"""

import logging
from datetime import date

from app.application.agents.orchestrator import AgentOrchestrator
from app.application.pipeline.realtime_ocr import RealtimeOcrService
from app.application.use_cases.auth_service import AuthService
from app.application.use_cases.classroom_service import ClassroomService
from app.application.use_cases.read_board_now import ReadBoardNow
from app.application.use_cases.seance_service import SeanceService
from app.config import settings
from app.infrastructure.ai.gemini_client import GeminiTextClient
from app.infrastructure.ai.gemini_embeddings import GeminiEmbeddingClient
from app.infrastructure.auth.security import Hs256TokenService, ScryptPasswordHasher
from app.infrastructure.files.attachment_extractor import MultiFormatAttachmentExtractor
from app.infrastructure.ocr.paddle_ocr import PaddleOcrEngine
from app.infrastructure.ocr.vision_llm_ocr import VisionLlmOcr
from app.infrastructure.pdf.summary_pdf import ReportLabPdfExporter
from app.infrastructure.persistence.classroom_repository import (
    PgVectorMemoryRepository,
    SqlClassroomRepository,
    SqlSeanceRepository,
)
from app.infrastructure.persistence.database import create_session_factory
from app.infrastructure.persistence.user_repository import SqlUserRepository
from app.infrastructure.vision.board_stream import OpenCvBoardStream
from app.infrastructure.vision.opencv_camera import OpenCvCamera
from app.infrastructure.vision.video_recorder import OpenCvVideoRecorder
from app.presentation.api.auth import set_auth_service
from app.presentation.api.classes import set_classroom_service
from app.presentation.api.seances import set_seance_service
from app.presentation.api.sessions import (
    set_read_board_use_case,
    set_realtime_ocr_service,
)
from app.presentation.api.video import set_frame_provider

logger = logging.getLogger(__name__)


class Container:
    """Dependency injection container (Composition Root)."""

    def __init__(self):
        # 1. Infrastructure Adapters
        self.session_factory = create_session_factory(settings.DATABASE_URL)
        self.user_repo = SqlUserRepository(self.session_factory)
        self.classroom_repo = SqlClassroomRepository(self.session_factory)
        self.seance_repo = SqlSeanceRepository(self.session_factory)
        self.vector_memory_repo = PgVectorMemoryRepository(self.session_factory)
        self.password_hasher = ScryptPasswordHasher()
        self.token_service = Hs256TokenService(
            secret_key=settings.AUTH_SECRET_KEY,
            expire_hours=settings.AUTH_TOKEN_EXPIRE_HOURS,
        )

        self.camera = OpenCvCamera(
            source=settings.CAMERA_SOURCE,
            target_fps=settings.CAMERA_FPS,
            fallback_source=settings.CAMERA_FALLBACK_SOURCE,
            usb_port=settings.CAMERA_USB_PORT,
            usb_path=settings.CAMERA_USB_PATH,
        )
        self.video_recorder = OpenCvVideoRecorder(
            camera=self.camera,
            output_dir=settings.DATA_DIR / "videos",
            fps=15,
        )
        self.pdf_exporter = ReportLabPdfExporter(output_dir=settings.DATA_DIR / "pdf")
        self.llm_client = GeminiTextClient(
            api_key=settings.GEMINI_API_KEY,
            model=settings.LLM_MODEL,
            timeout_s=settings.LLM_TIMEOUT_S,
            max_retries=settings.API_RETRIES,
        )
        self.embedding_client = GeminiEmbeddingClient(api_key=settings.GEMINI_API_KEY)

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

        self.board_stream = OpenCvBoardStream(
            camera=self.camera,
            vision_fps=settings.VISION_FPS,
            motion_ratio_max=max(settings.MOTION_RATIO_MAX, 0.012),
            stable_samples=settings.STABLE_SAMPLES,
            change_ratio_min=settings.CHANGE_RATIO_MIN,
            min_interval_s=settings.OCR_MIN_INTERVAL_S,
            heartbeat_s=settings.HEARTBEAT_S,
            max_output_side=settings.OUTPUT_WIDTH,
            start_paused=not settings.AUTO_OCR_ENABLED,
        )

        # 2. Application Use Cases & Multi-Agent Pipeline
        self.auth_service = AuthService(
            user_repo=self.user_repo,
            password_hasher=self.password_hasher,
            token_service=self.token_service,
        )
        self.classroom_service = ClassroomService(
            classroom_repo=self.classroom_repo,
            user_repo=self.user_repo,
        )
        self.orchestrator = AgentOrchestrator(self.llm_client)
        self.attachment_extractor = MultiFormatAttachmentExtractor(self.ocr_engine)
        self.seance_service = SeanceService(
            seance_repo=self.seance_repo,
            classroom_repo=self.classroom_repo,
            vector_memory=self.vector_memory_repo,
            embedding_client=self.embedding_client,
            orchestrator=self.orchestrator,
            pdf_exporter=self.pdf_exporter,
            video_recorder=self.video_recorder,
            attachment_extractor=self.attachment_extractor,
        )
        self.read_board_now = ReadBoardNow(
            frame_provider=self.camera,
            ocr_engine=self.ocr_engine,
        )
        self.realtime_ocr = RealtimeOcrService(
            board_stream=self.board_stream,
            ocr_engine=self.ocr_engine,
            auto_enabled=settings.AUTO_OCR_ENABLED,
            on_ocr_callback=self.seance_service.on_board_ocr_update,
        )

    def startup(self) -> None:
        """Start background services and wire presentation handlers."""
        logger.info("Initializing NIMO application container...")
        set_auth_service(self.auth_service)
        set_classroom_service(self.classroom_service)
        set_seance_service(self.seance_service)
        self.auth_service.ensure_default_admin(
            first_name="Admin",
            last_name="NIMO",
            email=settings.DEFAULT_ADMIN_EMAIL,
            password=settings.DEFAULT_ADMIN_PASSWORD,
            birthdate=date(1990, 1, 1),
            adresse="Administration",
        )
        set_frame_provider(self.camera)
        set_read_board_use_case(self.read_board_now)
        set_realtime_ocr_service(self.realtime_ocr)
        self.realtime_ocr.start()
        logger.info("NIMO application container startup complete (camera lazy until séance start).")

    def shutdown(self) -> None:
        """Gracefully release hardware and background workers."""
        logger.info("Shutting down NIMO application container...")
        self.video_recorder.stop_recording()
        self.realtime_ocr.stop()
        self.camera.stop()
        logger.info("NIMO container shutdown complete.")


container = Container()
