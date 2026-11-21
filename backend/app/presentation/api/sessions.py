"""Session and board reading endpoints."""

from app.application.use_cases.read_board_now import ReadBoardNow
from app.domain.errors import CameraError, OcrParseError, OcrUnavailableError
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

_read_board_use_case: ReadBoardNow | None = None


def set_read_board_use_case(use_case: ReadBoardNow) -> None:
    global _read_board_use_case
    _read_board_use_case = use_case


def get_read_board_use_case() -> ReadBoardNow:
    if _read_board_use_case is None:
        raise HTTPException(status_code=503, detail="ReadBoardNow use case not initialized")
    return _read_board_use_case


@router.post("/current/ocr-now")
async def ocr_now():
    """Trigger manual on-demand OCR of the current board frame."""
    use_case = get_read_board_use_case()
    try:
        result = use_case.execute()
        return {
            "status": "success",
            "raw_text": result.raw_text,
            "lines": [
                {
                    "text": line.text,
                    "order_index": line.order_index,
                    "kind": line.kind,
                    "confidence": line.confidence,
                }
                for line in result.lines
            ],
            "engine": result.engine,
            "duration_s": result.duration_s,
            "captured_at": result.captured_at.isoformat() if result.captured_at else None,
        }
    except CameraError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (OcrUnavailableError, OcrParseError) as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error during OCR: {e}") from e
