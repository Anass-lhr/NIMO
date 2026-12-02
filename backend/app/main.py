"""Main entry point for NIMO FastAPI backend."""

from contextlib import asynccontextmanager
from pathlib import Path

from app.config import settings
from app.container import container
from app.presentation.api.auth import router as auth_router
from app.presentation.api.classes import router as classes_router
from app.presentation.api.health import router as health_router
from app.presentation.api.seances import router as seances_router
from app.presentation.api.sessions import router as sessions_router
from app.presentation.api.video import router as video_router
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure runtime directories exist
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (settings.DATA_DIR / "pdf").mkdir(parents=True, exist_ok=True)
    (settings.DATA_DIR / "audio").mkdir(parents=True, exist_ok=True)
    (settings.DATA_DIR / "debug").mkdir(parents=True, exist_ok=True)
    (settings.DATA_DIR / "videos").mkdir(parents=True, exist_ok=True)

    container.startup()
    yield
    container.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(
        title="NIMO - Intelligent Multimodal Classroom Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount API routers
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(classes_router)
    app.include_router(seances_router)
    app.include_router(video_router)
    app.include_router(sessions_router)

    # Mount static frontend if built
    frontend_dist = Path("frontend/dist")
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()
