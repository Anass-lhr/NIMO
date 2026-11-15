"""Health check endpoint."""

from app.config import settings
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "app": "NIMO Classroom Assistant",
        "env": settings.APP_ENV,
        "language": settings.LANGUAGE,
        "ocr_engine": settings.OCR_ENGINE,
        "tts_engine": settings.TTS_ENGINE,
    }
