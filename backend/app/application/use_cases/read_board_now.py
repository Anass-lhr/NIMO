"""ReadBoardNow application use case (manual board OCR trigger)."""

import logging
from datetime import datetime

from app.application.dto import OcrLineDTO, OcrResultDTO
from app.domain.errors import CameraError
from app.domain.ports.ocr import OcrEngine
from app.domain.ports.vision import LiveFrameProvider
from app.domain.value_objects.board_image import BoardImage

logger = logging.getLogger(__name__)


class ReadBoardNow:
    """Use case orchestrating manual on-demand reading of the current whiteboard frame."""

    def __init__(self, frame_provider: LiveFrameProvider, ocr_engine: OcrEngine):
        self._frame_provider = frame_provider
        self._ocr_engine = ocr_engine

    def execute(self) -> OcrResultDTO:
        jpeg_bytes = self._frame_provider.latest_jpeg()
        if not jpeg_bytes:
            raise CameraError("No live camera frame available to read")

        status = self._frame_provider.status()
        now = datetime.now()

        board_image = BoardImage(
            jpeg_bytes=jpeg_bytes,
            captured_at=now,
            width=status.width,
            height=status.height,
            change_ratio=1.0,
        )

        ocr_result = self._ocr_engine.read(board_image)

        dto_lines = [
            OcrLineDTO(
                text=line.text,
                order_index=line.order_index,
                kind=str(line.kind),
                confidence=str(line.confidence),
            )
            for line in ocr_result.lines
        ]

        logger.info(
            "OCR complete: %d lines extracted in %.2fs (engine=%s)",
            len(dto_lines),
            ocr_result.duration_s,
            ocr_result.engine,
        )
        for line in dto_lines:
            logger.info("  -> [%s] %s", line.kind, line.text)

        return OcrResultDTO(
            lines=dto_lines,
            raw_text=ocr_result.raw_text,
            engine=ocr_result.engine,
            duration_s=round(ocr_result.duration_s, 2),
            captured_at=now,
        )
