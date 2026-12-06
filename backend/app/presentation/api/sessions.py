"""Session and board reading endpoints."""

import asyncio
import json

from app.application.pipeline.realtime_ocr import RealtimeOcrService
from app.application.use_cases.read_board_now import ReadBoardNow
from app.domain.entities.user import User, UserRole
from app.domain.errors import CameraError, OcrParseError, OcrUnavailableError
from app.presentation.api.auth import get_current_user, require_roles
from app.presentation.api.video import ensure_camera_started
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

_read_board_use_case: ReadBoardNow | None = None
_realtime_service: RealtimeOcrService | None = None


class AutoOcrToggleRequest(BaseModel):
    enabled: bool


def set_read_board_use_case(use_case: ReadBoardNow) -> None:
    global _read_board_use_case
    _read_board_use_case = use_case


def get_read_board_use_case() -> ReadBoardNow:
    if _read_board_use_case is None:
        raise HTTPException(status_code=503, detail="ReadBoardNow use case not initialized")
    return _read_board_use_case


def set_realtime_ocr_service(service: RealtimeOcrService) -> None:
    global _realtime_service
    _realtime_service = service


def get_realtime_ocr_service() -> RealtimeOcrService:
    if _realtime_service is None:
        raise HTTPException(status_code=503, detail="RealtimeOcrService not initialized")
    return _realtime_service


def broadcast_session_event(event: dict) -> None:
    """Broadcast a real-time event if the SSE service is initialized."""
    if _realtime_service is not None:
        _realtime_service.broadcast_event(event)


@router.post("/current/ocr-now")
async def ocr_now(
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Trigger manual on-demand OCR of the current board frame on a worker thread."""
    use_case = get_read_board_use_case()
    ensure_camera_started()
    try:
        result = await asyncio.to_thread(use_case.execute)
        if _realtime_service is not None:
            _realtime_service.notify_manual_result(result)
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


@router.get("/current/latest")
async def get_latest_board_state(_user: User = Depends(get_current_user)):
    """Return current realtime OCR pipeline state and latest transcription."""
    service = get_realtime_ocr_service()
    return service.get_state_snapshot()


@router.post("/current/auto")
async def toggle_auto_ocr(
    body: AutoOcrToggleRequest,
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Enable or pause automatic real-time board extraction."""
    service = get_realtime_ocr_service()
    return service.set_auto_enabled(body.enabled)


@router.get("/current/events")
async def stream_session_events(
    request: Request,
    once: bool = False,
    user: User = Depends(get_current_user),
):
    """Stream real-time OCR results, pipeline status, and class-scoped chat events over SSE."""
    service = get_realtime_ocr_service()

    def _student_is_allowed(event: dict) -> bool:
        if user.role != UserRole.STUDENT:
            return True
        if event.get("type") not in ("seance_message", "agent_message", "board_structured"):
            return True
        class_id = event.get("class_id")
        if class_id is None or user.id is None:
            return False
        try:
            from app.presentation.api.classes import get_classroom_service

            enrolled_ids = {c.id for c in get_classroom_service().list_classes_for_student(user.id)}
            return class_id in enrolled_ids
        except HTTPException:
            return False

    async def event_generator():
        initial = {"type": "snapshot", "data": service.get_state_snapshot()}
        yield f"data: {json.dumps(initial)}\n\n"
        if once:
            return

        loop = asyncio.get_running_loop()
        queue = service.subscribe(loop)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    if _student_is_allowed(event):
                        yield f"data: {json.dumps(event)}\n\n"
                except TimeoutError:
                    if await request.is_disconnected():
                        break
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            service.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
