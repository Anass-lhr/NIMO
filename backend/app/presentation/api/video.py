"""Video streaming and camera status endpoints."""

import asyncio

from app.domain.ports.vision import LiveFrameProvider
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse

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


async def _mjpeg_generator(provider: LiveFrameProvider):
    """Asynchronous generator yielding JPEG frames formatted for MJPEG streaming."""
    while True:
        jpeg = provider.latest_jpeg()
        if jpeg is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        # Stream at ~15-20 fps to conserve bandwidth
        await asyncio.sleep(0.05)


@router.get("/stream")
async def video_stream():
    """Stream live camera feed as MJPEG."""
    provider = get_frame_provider()
    return StreamingResponse(
        _mjpeg_generator(provider),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/snapshot")
async def video_snapshot():
    """Return the single latest JPEG frame."""
    provider = get_frame_provider()
    jpeg = provider.latest_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=503, detail="No camera frame available yet")
    return Response(content=jpeg, media_type="image/jpeg")


@router.get("/status")
async def camera_status():
    """Return camera connectivity status, resolution, and live FPS."""
    provider = get_frame_provider()
    status = provider.status()
    return {
        "state": status.state,
        "source": status.source,
        "fps": round(status.fps, 1),
        "width": status.width,
        "height": status.height,
        "last_frame_at": status.last_frame_at.isoformat() if status.last_frame_at else None,
        "error_message": status.error_message,
    }
