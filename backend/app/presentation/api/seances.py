"""Séance, multi-agent chat, video recording, and student PDF summary endpoints."""

import asyncio
from datetime import datetime
from pathlib import Path

from app.application.use_cases.seance_service import SeanceService
from app.domain.entities.classroom import Classroom
from app.domain.entities.seance import Seance, SeanceMessage
from app.domain.entities.user import User, UserRole
from app.domain.errors import AuthorizationError, CameraError, LlmError, ValidationError
from app.presentation.api.auth import get_current_user, require_roles
from app.presentation.api.sessions import broadcast_session_event
from app.presentation.api.video import ensure_camera_started
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/seances", tags=["seances"])

_seance_service: SeanceService | None = None


def set_seance_service(service: SeanceService) -> None:
    global _seance_service
    _seance_service = service


def get_seance_service() -> SeanceService:
    if _seance_service is None:
        raise HTTPException(status_code=503, detail="SeanceService not initialized")
    return _seance_service


class SeanceResponse(BaseModel):
    id: int
    title: str
    class_id: int
    class_label: str
    teacher_id: int
    status: str
    board_transcript: str
    summary_markdown: str | None = None
    has_pdf: bool
    video_path: str | None = None
    published_to_students: bool
    created_at: datetime | None = None


class MessageResponse(BaseModel):
    id: int | None
    seance_id: int
    sender: str
    agent_name: str | None = None
    content: str
    created_at: datetime | None = None


class SeanceDetailResponse(BaseModel):
    seance: SeanceResponse
    messages: list[MessageResponse]


class CreateSeanceRequest(BaseModel):
    class_id: int
    title: str | None = None


class ChatRequest(BaseModel):
    message: str = ""
    force_summary: bool = False
    add_to_summary: bool = False


class PublishRequest(BaseModel):
    published: bool


class DiscussionMessageRequest(BaseModel):
    message: str = Field(..., min_length=1)


class BoardIngestRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)


class BoardChunkResponse(BaseModel):
    id: int | None
    seance_id: int
    section_title: str
    chunk_type: str
    content: str
    formulas: list[str] = Field(default_factory=list)
    key_concepts: list[str] = Field(default_factory=list)
    capture_id: str | None = None
    created_at: datetime | None = None


def _to_seance_response(seance: Seance, cls: Classroom | None) -> SeanceResponse:
    assert seance.id is not None
    return SeanceResponse(
        id=seance.id,
        title=seance.title,
        class_id=seance.class_id,
        class_label=cls.label if cls is not None else f"Classe #{seance.class_id}",
        teacher_id=seance.teacher_id,
        status=seance.status,
        board_transcript=seance.board_transcript,
        summary_markdown=seance.summary_markdown,
        has_pdf=bool(seance.summary_pdf_path),
        video_path=seance.video_path,
        published_to_students=seance.published_to_students,
        created_at=seance.created_at,
    )


def _to_msg_response(msg: SeanceMessage) -> MessageResponse:
    return MessageResponse(
        id=msg.id,
        seance_id=msg.seance_id,
        sender=msg.sender,
        agent_name=msg.agent_name,
        content=msg.content,
        created_at=msg.created_at,
    )


@router.get("/recording/status")
async def get_recording_status(_user: User = Depends(get_current_user)):
    """Return current video recording status."""
    service = get_seance_service()
    return service.recording_status()


@router.get("", response_model=list[SeanceResponse])
async def list_seances(user: User = Depends(get_current_user)):
    """List séances accessible to the current user."""
    service = get_seance_service()
    items = service.list_seances_for_user(user)
    return [_to_seance_response(s, cls) for s, cls in items]


@router.post("", response_model=SeanceResponse, status_code=201)
async def create_seance(
    body: CreateSeanceRequest,
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Create a new teaching séance for a selected class/group and mark it active."""
    assert user.id is not None
    service = get_seance_service()
    try:
        seance, cls = service.create_seance(
            teacher_id=user.id,
            class_id=body.class_id,
            title=body.title,
            acting_role=user.role,
        )
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    ensure_camera_started()
    return _to_seance_response(seance, cls)


@router.delete("/{seance_id}")
async def delete_seance(
    seance_id: int,
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Delete a teaching séance and its vector memory (owner teacher or admin)."""
    service = get_seance_service()
    try:
        deleted = service.delete_seance(seance_id, acting_user=user)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Séance introuvable")
    return {"status": "deleted", "id": seance_id}


@router.get("/{seance_id}", response_model=SeanceDetailResponse)
async def get_seance_detail(seance_id: int, user: User = Depends(get_current_user)):
    """Get séance details and message history."""
    service = get_seance_service()
    try:
        seance, cls, messages = service.get_seance_detail(seance_id, acting_user=user)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SeanceDetailResponse(
        seance=_to_seance_response(seance, cls),
        messages=[_to_msg_response(m) for m in messages],
    )


@router.post("/{seance_id}/activate", response_model=SeanceResponse)
async def activate_seance(
    seance_id: int,
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Set a séance as the active target for live board updates."""
    service = get_seance_service()
    try:
        seance, cls = service.set_active_seance(seance_id)
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    ensure_camera_started()
    return _to_seance_response(seance, cls)


@router.post("/{seance_id}/chat")
async def chat_with_agents(
    seance_id: int,
    body: ChatRequest,
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Send a teacher message through the multi-agent orchestrator."""
    service = get_seance_service()
    try:
        user_msg, assistant_msg, run_res, seance = service.send_chat(
            seance_id=seance_id,
            message=body.message,
            force_summary=body.force_summary,
            add_to_summary=body.add_to_summary,
        )
        _, cls, _ = service.get_seance_detail(seance_id, acting_user=user)
        chunks = [service._serialize_board_chunk(c) for c in service.list_board_chunks(seance_id, acting_user=user)]
    except ValidationError as exc:
        raise HTTPException(status_code=400 if "vide" in str(exc).lower() else 404, detail=str(exc)) from exc
    except LlmError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "user_message": _to_msg_response(user_msg),
        "assistant_message": _to_msg_response(assistant_msg),
        "steps": run_res.steps,
        "seance": _to_seance_response(seance, cls),
        "board_chunks": chunks,
    }


@router.post("/{seance_id}/chat-upload")
async def chat_with_attachment(
    seance_id: int,
    file: UploadFile = File(...),
    message: str = Form(""),
    add_to_summary: bool = Form(False),
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Upload an image or file, vectorize its extracted content, and run the multi-agent chat."""
    service = get_seance_service()
    data = await file.read()
    filename = file.filename or "piece_jointe"
    content_type = file.content_type or ""

    try:
        user_msg, assistant_msg, run_res, seance, updated_chunks = await asyncio.to_thread(
            service.send_chat_with_attachment,
            seance_id=seance_id,
            message=message,
            filename=filename,
            content_type=content_type,
            data=data,
            add_to_summary=add_to_summary,
        )
        _, cls, _ = service.get_seance_detail(seance_id, acting_user=user)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        status = 404 if "introuvable" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except LlmError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    serialized_chunks = [service._serialize_board_chunk(c) for c in updated_chunks]
    broadcast_session_event(
        {
            "type": "board_structured",
            "seance_id": seance_id,
            "class_id": seance.class_id,
            "board_transcript": seance.board_transcript,
            "chunks": serialized_chunks,
        }
    )
    return {
        "user_message": _to_msg_response(user_msg),
        "assistant_message": _to_msg_response(assistant_msg),
        "steps": run_res.steps,
        "seance": _to_seance_response(seance, cls),
        "board_chunks": serialized_chunks,
        "attachment_name": filename,
    }


@router.post("/{seance_id}/generate-summary")
async def generate_summary(
    seance_id: int,
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Run Summary -> Style -> QA pipeline and generate the student PDF summary."""
    service = get_seance_service()
    try:
        run_res, seance = service.generate_summary(seance_id)
        _, cls, messages = service.get_seance_detail(seance_id, acting_user=user)
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LlmError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "agent_name": run_res.agent_name,
        "steps": run_res.steps,
        "style_feedback": run_res.style_feedback,
        "qa_notes": run_res.qa_notes,
        "seance": _to_seance_response(seance, cls),
        "messages": [_to_msg_response(m) for m in messages],
    }


@router.post("/{seance_id}/publish", response_model=SeanceResponse)
async def publish_seance(
    seance_id: int,
    body: PublishRequest,
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Publish or unpublish a validated séance summary PDF to enrolled students."""
    service = get_seance_service()
    try:
        seance = service.set_published(seance_id, body.published)
        _, cls, _ = service.get_seance_detail(seance_id, acting_user=user)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _to_seance_response(seance, cls)


@router.post("/{seance_id}/discuss", response_model=MessageResponse)
async def post_seance_discussion(
    seance_id: int,
    body: DiscussionMessageRequest,
    user: User = Depends(get_current_user),
):
    """Post a discussion message between enrolled students and the teacher of the séance."""
    service = get_seance_service()
    try:
        msg, class_id = service.post_discussion_message(
            seance_id=seance_id,
            acting_user=user,
            message=body.message,
        )
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    resp = _to_msg_response(msg)
    broadcast_session_event(
        {
            "type": "seance_message",
            "seance_id": seance_id,
            "class_id": class_id,
            "message": resp.model_dump(mode="json"),
        }
    )
    return resp


@router.get("/{seance_id}/pdf")
async def download_seance_pdf(seance_id: int, user: User = Depends(get_current_user)):
    """Download the generated PDF summary file for a séance."""
    service = get_seance_service()
    try:
        seance = service.assert_can_download_pdf(seance_id, acting_user=user)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not seance.summary_pdf_path or not Path(seance.summary_pdf_path).exists():
        raise HTTPException(status_code=404, detail="Fiche PDF non générée pour cette séance")

    return FileResponse(
        path=seance.summary_pdf_path,
        media_type="application/pdf",
        filename=f"NIMO_seance_{seance_id}.pdf",
    )


@router.post("/{seance_id}/record/start")
async def start_seance_recording(
    seance_id: int,
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Start MP4 video recording of the current séance from the live camera."""
    service = get_seance_service()
    ensure_camera_started()
    try:
        return service.start_recording(seance_id)
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CameraError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/{seance_id}/record/stop")
async def stop_seance_recording(
    seance_id: int,
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Stop active MP4 video recording for a séance."""
    service = get_seance_service()
    try:
        return service.stop_recording(seance_id)
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{seance_id}/board-chunks", response_model=list[BoardChunkResponse])
async def list_seance_board_chunks(seance_id: int, user: User = Depends(get_current_user)):
    """List structured whiteboard sections saved in the séance vector memory."""
    service = get_seance_service()
    try:
        items = service.list_board_chunks(seance_id, acting_user=user)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [BoardChunkResponse(**service._serialize_board_chunk(it)) for it in items]


@router.post("/{seance_id}/board-ingest")
async def ingest_seance_board(
    seance_id: int,
    body: BoardIngestRequest,
    user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Manually ingest whiteboard text, structure it, and save chunks into vector memory."""
    service = get_seance_service()
    try:
        cleaned_text, chunks = service.ingest_manual_board(
            seance_id=seance_id,
            raw_text=body.raw_text,
            acting_user=user,
        )
        seance, _cls, _msgs = service.get_seance_detail(seance_id, acting_user=user)
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    serialized = [service._serialize_board_chunk(it) for it in chunks]
    broadcast_session_event(
        {
            "type": "board_structured",
            "seance_id": seance_id,
            "class_id": seance.class_id,
            "board_transcript": cleaned_text,
            "chunks": serialized,
        }
    )
    return {
        "board_transcript": cleaned_text,
        "chunks": serialized,
    }


@router.get("/{seance_id}/memory/search")
async def search_seance_vector_memory(
    seance_id: int,
    q: str,
    top_k: int = 5,
    user: User = Depends(get_current_user),
):
    """Semantic vector similarity search over board extractions and agent interactions."""
    service = get_seance_service()
    try:
        hits = service.search_memory(
            seance_id=seance_id,
            query=q,
            acting_user=user,
            top_k=min(max(1, top_k), 20),
        )
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return [
        {
            "id": h.id,
            "source_type": h.source_type,
            "agent_name": h.agent_name,
            "content": h.content,
            "metadata": h.metadata,
            "embedding_dim": len(h.embedding),
            "created_at": h.created_at.isoformat() if h.created_at else None,
        }
        for h in hits
    ]
