"""Video streaming and camera status endpoints."""

import asyncio

from app.domain.entities.user import User, UserRole
from app.domain.ports.vision import LiveFrameProvider
from app.domain.value_objects.camera import CameraState
from app.presentation.api.auth import get_current_user, require_roles
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/video", tags=["video"])

# Global provider instance injected by container
_frame_provider: LiveFrameProvider | None = None


def set_frame_provider(provider: LiveFrameProvider) -> None:
    global _frame_provider
    _frame_provider = provider


def get_frame_provider() -> LiveFrameProvider:
    if _frame_provider is None:
        raise HTTPException(status_code=503, detail="Camera frame provider not initialized")
    return _frame_provider


def ensure_camera_started(retry: bool = False) -> None:
    """Lazily start the camera capture thread (or trigger immediate reconnect)."""
    if _frame_provider is None:
        return
    if retry and hasattr(_frame_provider, "retry_now"):
        _frame_provider.retry_now()
    elif hasattr(_frame_provider, "start"):
        _frame_provider.start()


class CameraSourceRequest(BaseModel):
    source: str = Field(..., min_length=1)
    fallback_source: str | None = None


def _serialize_status(status, provider: LiveFrameProvider | None = None) -> dict:
    info = provider.connection_info() if provider is not None and hasattr(provider, "connection_info") else {}
    return {
        "state": status.state,
        "source": status.source,
        "mode": info.get("mode", "direct"),
        "configured_source": info.get("configured_source", status.source),
        "fps": round(status.fps, 1),
        "width": status.width,
        "height": status.height,
        "last_frame_at": status.last_frame_at.isoformat() if status.last_frame_at else None,
        "error_message": status.error_message,
    }


async def _mjpeg_generator(provider: LiveFrameProvider):
    """Asynchronous generator yielding JPEG frames formatted for MJPEG streaming."""
    while True:
        jpeg = provider.latest_jpeg()
        if jpeg is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        # Stream at ~15-20 fps to conserve bandwidth
        await asyncio.sleep(0.05)


@router.get("/stream")
async def video_stream(_user: User = Depends(get_current_user)):
    """Stream live camera feed as MJPEG."""
    provider = get_frame_provider()
    if provider.latest_jpeg() is None and provider.status().state != CameraState.CONNECTED:
        raise HTTPException(status_code=503, detail="Caméra non disponible")
    return StreamingResponse(
        _mjpeg_generator(provider),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/snapshot")
async def video_snapshot(_user: User = Depends(get_current_user)):
    """Return the single latest JPEG frame."""
    provider = get_frame_provider()
    jpeg = provider.latest_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=503, detail="No camera frame available yet")
    return Response(content=jpeg, media_type="image/jpeg")


@router.post("/connect")
async def connect_camera(
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Start camera capture or trigger an immediate reconnect check."""
    provider = get_frame_provider()
    ensure_camera_started(retry=True)
    return _serialize_status(provider.status(), provider)


@router.post("/source")
async def switch_camera_source(
    body: CameraSourceRequest,
    _user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMINISTRATOR)),
):
    """Switch active camera source (e.g. 'usb_tethering' or Wi-Fi/URL) and reconnect."""
    provider = get_frame_provider()
    if hasattr(provider, "set_source"):
        provider.set_source(body.source, fallback_source=body.fallback_source)
    else:
        ensure_camera_started(retry=True)
    return _serialize_status(provider.status(), provider)


@router.get("/status")
async def camera_status(_user: User = Depends(get_current_user)):
    """Return camera connectivity status, resolution, and live FPS."""
    provider = get_frame_provider()
    return _serialize_status(provider.status(), provider)
