"""Integration tests for NIMO API endpoints."""

import asyncio
import json
import time
from datetime import date, datetime

import cv2
import numpy as np
import pytest
from app.application.agents.orchestrator import AgentOrchestrator
from app.application.pipeline.realtime_ocr import RealtimeOcrService
from app.application.use_cases.auth_service import AuthService
from app.application.use_cases.classroom_service import ClassroomService
from app.application.use_cases.read_board_now import ReadBoardNow
from app.application.use_cases.seance_service import SeanceService
from app.domain.value_objects.board_image import BoardImage
from app.domain.value_objects.camera import CameraState, CameraStatus
from app.domain.value_objects.ocr import Confidence, LineKind, OcrLine, OcrResult
from app.infrastructure.ai.gemini_embeddings import GeminiEmbeddingClient
from app.infrastructure.auth.security import Hs256TokenService, ScryptPasswordHasher
from app.infrastructure.files.attachment_extractor import MultiFormatAttachmentExtractor
from app.infrastructure.pdf.summary_pdf import ReportLabPdfExporter
from app.infrastructure.persistence.classroom_repository import (
    PgVectorMemoryRepository,
    SqlClassroomRepository,
    SqlSeanceRepository,
)
from app.infrastructure.persistence.database import create_session_factory
from app.infrastructure.persistence.user_repository import SqlUserRepository
from app.main import app
from app.presentation.api.auth import set_auth_service
from app.presentation.api.classes import set_classroom_service
from app.presentation.api.seances import set_seance_service
from app.presentation.api.sessions import set_read_board_use_case, set_realtime_ocr_service
from app.presentation.api.video import set_frame_provider
from httpx import ASGITransport, AsyncClient


class MockFrameProvider:
    def latest_jpeg(self) -> bytes | None:
        return b"\xff\xd8\xff\xe0mock_jpeg_content"

    def status(self) -> CameraStatus:
        return CameraStatus(
            state=CameraState.CONNECTED,
            source="http://mock-cam/video",
            fps=28.5,
            width=1920,
            height=1080,
            last_frame_at=datetime.now(),
        )


class MockOcrEngine:
    def read(self, image: BoardImage) -> OcrResult:
        lines = [
            OcrLine(text="ANALYSE NUMERIQUE", order_index=0, kind=LineKind.TITLE, confidence=Confidence.HIGH),
            OcrLine(text="f(x) = x^{2} + 2x + 1", order_index=1, kind=LineKind.FORMULA, confidence=Confidence.HIGH),
            OcrLine(text="NIMO: resume", order_index=2, kind=LineKind.TEXT, confidence=Confidence.HIGH),
        ]
        return OcrResult(
            lines=lines,
            raw_text="\n".join(l.text for l in lines),
            engine="paddleocr (pp-ocr)",
            duration_s=0.25,
            created_at=datetime.now(),
        )


class MockBoardStream:
    def __init__(self):
        self._paused = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def next_image(self, timeout: float) -> BoardImage | None:
        return None

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def watcher_state(self) -> str:
        return "paused" if self._paused else "idle"


class MockLlmClient:
    recorded_prompts: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        MockLlmClient.recorded_prompts.append(user_prompt)
        lower = system_prompt.lower()
        if "styleagent" in lower:
            return json.dumps(
                {
                    "feedback": "Niveau bien adapté.",
                    "revised_markdown": "# Cours Analyse\n\n## 1. Points Clés\n- Dérivée et intégrale.",
                }
            )
        if "qaagent" in lower:
            return json.dumps(
                {
                    "qa_notes": "Formules exactes vérifiées.",
                    "final_markdown": "# Cours Analyse Validé\n\n## 1. Points Clés\n- f(x) = x^2 + 2x + 1.",
                }
            )
        if "summaryagent" in lower:
            return "# Brouillon Analyse"
        return "LiveAgent: Explication claire du contenu au tableau."


class MockVideoRecorder:
    def __init__(self):
        self.recording = False
        self.seance_id = None
        self.path = None

    def start_recording(self, seance_id: int) -> str:
        self.recording = True
        self.seance_id = seance_id
        self.path = f"data/videos/mock_seance_{seance_id}.mp4"
        return self.path

    def stop_recording(self) -> str | None:
        self.recording = False
        self.seance_id = None
        return self.path

    def status(self) -> dict:
        return {
            "recording": self.recording,
            "seance_id": self.seance_id,
            "video_path": self.path,
            "started_at": None,
        }


@pytest.fixture(autouse=True)
def setup_api_dependencies(tmp_path):
    """Wire mock providers and an isolated in-memory DB for API integration tests."""
    mock_cam = MockFrameProvider()
    mock_ocr = MockOcrEngine()
    use_case = ReadBoardNow(frame_provider=mock_cam, ocr_engine=mock_ocr)

    session_factory = create_session_factory("sqlite:///:memory:")
    user_repo = SqlUserRepository(session_factory)
    cls_repo = SqlClassroomRepository(session_factory)
    seance_repo = SqlSeanceRepository(session_factory)
    vector_repo = PgVectorMemoryRepository(session_factory)
    embedding_client = GeminiEmbeddingClient(api_key=None)

    auth_service = AuthService(
        user_repo=user_repo,
        password_hasher=ScryptPasswordHasher(),
        token_service=Hs256TokenService(secret_key="integration-test-secret", expire_hours=24),
    )
    auth_service.ensure_default_admin(
        first_name="Admin",
        last_name="NIMO",
        email="admin@nimo.edu",
        password="TestPass123!",
        birthdate=date(1990, 1, 1),
        adresse="Administration",
    )
    classroom_service = ClassroomService(classroom_repo=cls_repo, user_repo=user_repo)
    seance_service = SeanceService(
        seance_repo=seance_repo,
        classroom_repo=cls_repo,
        vector_memory=vector_repo,
        embedding_client=embedding_client,
        orchestrator=AgentOrchestrator(MockLlmClient()),
        pdf_exporter=ReportLabPdfExporter(output_dir=tmp_path / "pdf"),
        video_recorder=MockVideoRecorder(),
        attachment_extractor=MultiFormatAttachmentExtractor(mock_ocr),
    )
    realtime = RealtimeOcrService(
        board_stream=MockBoardStream(),
        ocr_engine=mock_ocr,
        auto_enabled=True,
        on_ocr_callback=seance_service.on_board_ocr_update,
    )

    set_auth_service(auth_service)
    set_classroom_service(classroom_service)
    set_seance_service(seance_service)
    set_frame_provider(mock_cam)
    set_read_board_use_case(use_case)
    set_realtime_ocr_service(realtime)
    yield


async def _login_as_admin(client: AsyncClient) -> None:
    res = await client.post(
        "/api/auth/login",
        json={"identifier": "admin@nimo.edu", "password": "TestPass123!"},
    )
    assert res.status_code == 200


@pytest.mark.asyncio
async def test_api_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/health")

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "NIMO" in data["app"]
    assert "ocr_engine" in data


@pytest.mark.asyncio
async def test_api_video_status_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await _login_as_admin(client)
        res = await client.get("/api/video/status")

    assert res.status_code == 200
    data = res.json()
    assert data["state"] == "CONNECTED"
    assert data["width"] == 1920
    assert data["height"] == 1080
    assert data["fps"] > 0


@pytest.mark.asyncio
async def test_api_ocr_now_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await _login_as_admin(client)
        res = await client.post("/api/sessions/current/ocr-now")

    assert res.status_code == 200
    data = res.json()
    assert len(data["lines"]) == 3
    assert "raw_text" in data
    assert "ANALYSE NUMERIQUE" in data["raw_text"]
    assert data["engine"] == "paddleocr (pp-ocr)"
    assert data["duration_s"] == 0.25

    # Check line kinds and math formula detection
    titles = [l for l in data["lines"] if l["kind"] == "title"]
    formulas = [l for l in data["lines"] if l["kind"] == "formula"]

    assert len(titles) == 1
    assert titles[0]["text"] == "ANALYSE NUMERIQUE"

    assert len(formulas) == 1
    assert "x^{2}" in formulas[0]["text"]


@pytest.mark.asyncio
async def test_api_realtime_latest_auto_and_sse():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await _login_as_admin(client)
        res_latest = await client.get("/api/sessions/current/latest")
        assert res_latest.status_code == 200
        snap = res_latest.json()
        assert snap["auto_enabled"] is True
        assert snap["state"] == "watching"

        res_pause = await client.post("/api/sessions/current/auto", json={"enabled": False})
        assert res_pause.status_code == 200
        assert res_pause.json()["auto_enabled"] is False
        assert res_pause.json()["state"] == "paused"

        res_resume = await client.post("/api/sessions/current/auto", json={"enabled": True})
        assert res_resume.status_code == 200
        assert res_resume.json()["auto_enabled"] is True

        # Manual read also updates latest snapshot
        res_ocr = await client.post("/api/sessions/current/ocr-now")
        assert res_ocr.status_code == 200

        res_sse = await client.get("/api/sessions/current/events?once=true")
        assert res_sse.status_code == 200
        assert "text/event-stream" in res_sse.headers["content-type"]
        first_data_line = next(
            line for line in res_sse.text.splitlines() if line.startswith("data: ")
        )
        payload = json.loads(first_data_line[len("data: "):])
        assert payload["type"] == "snapshot"
        assert payload["data"]["latest_result"] is not None
        assert "ANALYSE NUMERIQUE" in payload["data"]["latest_result"]["raw_text"]


@pytest.mark.asyncio
async def test_unauthenticated_requests_are_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/auth/me")).status_code == 401
        assert (await client.get("/api/video/status")).status_code == 401
        assert (await client.get("/api/sessions/current/latest")).status_code == 401
        assert (await client.post("/api/sessions/current/ocr-now")).status_code == 401


@pytest.mark.asyncio
async def test_student_teacher_and_admin_rbac_flows():
    transport = ASGITransport(app=app)

    # 0. Public self-registration endpoint must not exist
    async with AsyncClient(transport=transport, base_url="http://test") as anon_client:
        res_reg = await anon_client.post(
            "/api/auth/register",
            json={
                "first_name": "Sara",
                "last_name": "El Idrissi",
                "matricule": "ETU-101",
                "email": "sara@ecole.ma",
                "password": "password123",
                "birthdate": "2003-04-12",
                "adresse": "Rabat",
                "role": "student",
            },
        )
        assert res_reg.status_code in (404, 405)

    # 1. Administrator creates student, teacher, and second administrator
    async with AsyncClient(transport=transport, base_url="http://test") as admin_client:
        await _login_as_admin(admin_client)

        res_stu = await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Sara",
                "last_name": "El Idrissi",
                "matricule": "ETU-101",
                "email": "sara@ecole.ma",
                "password": "password123",
                "birthdate": "2003-04-12",
                "adresse": "Rabat",
                "role": "student",
            },
        )
        assert res_stu.status_code == 201
        assert "password_hash" not in res_stu.json()

        res_teach = await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Karim",
                "last_name": "Mansouri",
                "matricule": "PROF-202",
                "email": "karim@ecole.ma",
                "password": "password123",
                "birthdate": "1982-09-01",
                "adresse": "Casablanca",
                "role": "teacher",
            },
        )
        assert res_teach.status_code == 201

        res_new_admin = await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Nadia",
                "last_name": "Admin",
                "email": "nadia.admin@nimo.edu",
                "password": "password123",
                "birthdate": "1988-02-15",
                "adresse": "Campus Central",
                "role": "administrator",
            },
        )
        assert res_new_admin.status_code == 201
        created_id = res_new_admin.json()["id"]

        res_users = await admin_client.get("/api/auth/users")
        assert res_users.status_code == 200
        assert len(res_users.json()) == 4

        assert (await admin_client.delete(f"/api/auth/users/{created_id}")).status_code == 200
        assert (await admin_client.post("/api/auth/logout")).status_code == 200
        assert (await admin_client.get("/api/auth/me")).status_code == 401

    # 2. Student logs in via matricule -> read allowed, capture control & admin endpoints forbidden
    async with AsyncClient(transport=transport, base_url="http://test") as stu_client:
        res_login = await stu_client.post(
            "/api/auth/login",
            json={"identifier": "ETU-101", "password": "password123"},
        )
        assert res_login.status_code == 200
        assert res_login.json()["user"]["role"] == "student"

        assert (await stu_client.get("/api/auth/me")).status_code == 200
        assert (await stu_client.get("/api/video/status")).status_code == 200
        assert (await stu_client.get("/api/sessions/current/events?once=true")).status_code == 200
        assert (await stu_client.post("/api/sessions/current/ocr-now")).status_code == 403
        assert (await stu_client.post("/api/sessions/current/auto", json={"enabled": False})).status_code == 403
        assert (await stu_client.get("/api/auth/users")).status_code == 403

    # 3. Teacher logs in -> capture controls allowed, admin endpoints forbidden
    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        res_login = await teach_client.post(
            "/api/auth/login",
            json={"identifier": "karim@ecole.ma", "password": "password123"},
        )
        assert res_login.status_code == 200
        assert res_login.json()["user"]["role"] == "teacher"

        assert (await teach_client.post("/api/sessions/current/ocr-now")).status_code == 200
        assert (await teach_client.post("/api/sessions/current/auto", json={"enabled": False})).status_code == 200
        assert (await teach_client.get("/api/auth/users")).status_code == 403


@pytest.mark.asyncio
async def test_api_ocr_now_does_not_block_event_loop():
    """Verify slow synchronous OCR runs in a worker thread without blocking FastAPI's event loop."""

    class SlowMockOcrEngine(MockOcrEngine):
        def read(self, image: BoardImage) -> OcrResult:
            time.sleep(0.35)
            return super().read(image)

    set_read_board_use_case(
        ReadBoardNow(frame_provider=MockFrameProvider(), ocr_engine=SlowMockOcrEngine())
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await _login_as_admin(client)

        async def _timed_health():
            t0 = time.perf_counter()
            r = await client.get("/api/health")
            return r.status_code, time.perf_counter() - t0

        async def _timed_ocr():
            await asyncio.sleep(0.02)
            return await client.post("/api/sessions/current/ocr-now")

        async def _delayed_health():
            await asyncio.sleep(0.05)
            return await _timed_health()

        ocr_res, (health_status, health_elapsed) = await asyncio.gather(
            _timed_ocr(), _delayed_health()
        )

    assert ocr_res.status_code == 200
    assert health_status == 200
    assert health_elapsed < 0.25


@pytest.mark.asyncio
async def test_admin_classes_teacher_seance_agents_and_student_pdf():
    transport = ASGITransport(app=app)

    # 1. Admin creates student, teacher, and class
    async with AsyncClient(transport=transport, base_url="http://test") as admin_client:
        await _login_as_admin(admin_client)
        stu = (
            await admin_client.post(
                "/api/auth/users",
                json={
                    "first_name": "Lina",
                    "last_name": "Kabbaj",
                    "matricule": "ETU-501",
                    "email": "lina@ecole.ma",
                    "password": "password123",
                    "birthdate": "2002-06-15",
                    "adresse": "Rabat",
                    "role": "student",
                },
            )
        ).json()
        await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Samir",
                "last_name": "Tazi",
                "matricule": "ETU-502",
                "email": "other.stu@ecole.ma",
                "password": "password123",
                "birthdate": "2002-07-20",
                "adresse": "Rabat",
                "role": "student",
            },
        )
        teach = (
            await admin_client.post(
                "/api/auth/users",
                json={
                    "first_name": "Prof",
                    "last_name": "Bennani",
                    "matricule": "PROF-501",
                    "email": "prof@ecole.ma",
                    "password": "password123",
                    "birthdate": "1980-01-10",
                    "adresse": "Rabat",
                    "role": "teacher",
                },
            )
        ).json()
        await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Other",
                "last_name": "Prof",
                "matricule": "PROF-502",
                "email": "other.prof@ecole.ma",
                "password": "password123",
                "birthdate": "1982-02-10",
                "adresse": "Rabat",
                "role": "teacher",
            },
        )
        cls_res = await admin_client.post(
            "/api/classes",
            json={
                "year": 5,
                "specialite": "ai_data",
                "group_name": "G1",
                "student_ids": [],
                "teacher_ids": [],
            },
        )
        assert cls_res.status_code == 201
        cls_data = cls_res.json()
        assert cls_data["year"] == 5
        assert cls_data["specialite"] == "ai_data"
        assert cls_data["student_ids"] == []
        assert cls_data["teacher_ids"] == []

        assign_stu_res = await admin_client.put(
            f"/api/classes/{cls_data['id']}/students",
            json={"student_ids": [stu["id"]]},
        )
        assert assign_stu_res.status_code == 200
        assert assign_stu_res.json()["student_ids"] == [stu["id"]]

        assign_res = await admin_client.put(
            f"/api/classes/{cls_data['id']}/teachers",
            json={"teacher_ids": [teach["id"]]},
        )
        assert assign_res.status_code == 200
        assert assign_res.json()["teacher_ids"] == [teach["id"]]

    # 2. Teacher logs in, creates seance, records video, chats with live_agent, generates & publishes PDF
    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        assert (
            await teach_client.post(
                "/api/auth/login",
                json={"identifier": "prof@ecole.ma", "password": "password123"},
            )
        ).status_code == 200

        # Non-admin cannot create class
        assert (
            await teach_client.post(
                "/api/classes",
                json={"year": 1, "specialite": "developement", "group_name": "G2", "student_ids": []},
            )
        ).status_code == 403

        sea_res = await teach_client.post(
            "/api/seances",
            json={"class_id": cls_data["id"], "title": "Séance 1 — CNN"},
        )
        assert sea_res.status_code == 201
        seance_id = sea_res.json()["id"]

        # Start & stop recording
        rec_start = await teach_client.post(f"/api/seances/{seance_id}/record/start")
        assert rec_start.status_code == 200
        assert rec_start.json()["recording"] is True
        rec_stop = await teach_client.post(f"/api/seances/{seance_id}/record/stop")
        assert rec_stop.status_code == 200
        assert rec_stop.json()["recording"] is False

        # Trigger OCR capture -> saves board_extract + NIMO: command in vector DB
        ocr_res = await teach_client.post("/api/sessions/current/ocr-now")
        assert ocr_res.status_code == 200

        # Chat with orchestrator -> live_agent (stored in vector memory)
        chat_res = await teach_client.post(
            f"/api/seances/{seance_id}/chat",
            json={"message": "Explique l'équation du tableau"},
        )
        assert chat_res.status_code == 200
        assert chat_res.json()["assistant_message"]["agent_name"] == "live_agent"

        # Semantic search over vector memory returns embedded entries
        search_res = await teach_client.get(
            f"/api/seances/{seance_id}/memory/search?q=ANALYSE+NUMERIQUE&top_k=5"
        )
        assert search_res.status_code == 200
        hits = search_res.json()
        assert len(hits) >= 1
        assert all(h["embedding_dim"] == 768 for h in hits)
        assert any(h["source_type"] == "board_extract" for h in hits)

        # Generate validated summary (Summary -> Style -> QA) + PDF (not yet published)
        sum_res = await teach_client.post(f"/api/seances/{seance_id}/generate-summary")
        assert sum_res.status_code == 200
        assert sum_res.json()["seance"]["has_pdf"] is True

    # 3a. Enrolled student sees seance chat, cannot control seance or download unpublished PDF, can discuss
    async with AsyncClient(transport=transport, base_url="http://test") as stu_client:
        assert (
            await stu_client.post(
                "/api/auth/login",
                json={"identifier": "ETU-501", "password": "password123"},
            )
        ).status_code == 200
        list_res = await stu_client.get("/api/seances")
        assert list_res.status_code == 200
        assert len(list_res.json()) == 1
        assert list_res.json()[0]["id"] == seance_id

        detail_res = await stu_client.get(f"/api/seances/{seance_id}")
        assert detail_res.status_code == 200

        # Unpublished PDF is forbidden for students
        assert (await stu_client.get(f"/api/seances/{seance_id}/pdf")).status_code == 403

        # Student cannot control any seance action
        assert (
            await stu_client.post(
                "/api/seances",
                json={"class_id": cls_data["id"], "title": "Hack Seance"},
            )
        ).status_code == 403
        assert (
            await stu_client.post(
                f"/api/seances/{seance_id}/chat",
                json={"message": "nimo: hack"},
            )
        ).status_code == 403
        assert (
            await stu_client.post(f"/api/seances/{seance_id}/generate-summary")
        ).status_code == 403
        assert (
            await stu_client.post(f"/api/seances/{seance_id}/record/start")
        ).status_code == 403
        assert (
            await stu_client.post(
                f"/api/seances/{seance_id}/publish",
                json={"published": True},
            )
        ).status_code == 403
        assert (await stu_client.delete(f"/api/seances/{seance_id}")).status_code == 403

        # Student posts discussion question to teacher
        stu_msg_res = await stu_client.post(
            f"/api/seances/{seance_id}/discuss",
            json={"message": "Pouvez-vous expliquer l'étape 2 ?"},
        )
        assert stu_msg_res.status_code == 200
        assert stu_msg_res.json()["sender"] == "student"

    # 3b. Teacher publishes PDF and replies to student
    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        assert (
            await teach_client.post(
                "/api/auth/login",
                json={"identifier": "PROF-501", "password": "password123"},
            )
        ).status_code == 200
        pub_res = await teach_client.post(
            f"/api/seances/{seance_id}/publish",
            json={"published": True},
        )
        assert pub_res.status_code == 200
        assert pub_res.json()["published_to_students"] is True

        reply_res = await teach_client.post(
            f"/api/seances/{seance_id}/discuss",
            json={"message": "Oui, regardez la page 1 du résumé."},
        )
        assert reply_res.status_code == 200
        assert reply_res.json()["sender"] == "teacher"

    # 3c. Enrolled student downloads published PDF & sees both discussion messages
    async with AsyncClient(transport=transport, base_url="http://test") as stu_client:
        assert (
            await stu_client.post(
                "/api/auth/login",
                json={"identifier": "ETU-501", "password": "password123"},
            )
        ).status_code == 200
        pdf_res = await stu_client.get(f"/api/seances/{seance_id}/pdf")
        assert pdf_res.status_code == 200
        assert "application/pdf" in pdf_res.headers["content-type"]
        assert pdf_res.content.startswith(b"%PDF")

        detail_after = (await stu_client.get(f"/api/seances/{seance_id}")).json()
        contents = [m["content"] for m in detail_after["messages"]]
        assert "Pouvez-vous expliquer l'étape 2 ?" in contents
        assert "Oui, regardez la page 1 du résumé." in contents

    # 3d. Unenrolled student cannot see the seance, download PDF, or discuss
    async with AsyncClient(transport=transport, base_url="http://test") as other_stu_client:
        assert (
            await other_stu_client.post(
                "/api/auth/login",
                json={"identifier": "ETU-502", "password": "password123"},
            )
        ).status_code == 200
        assert (await other_stu_client.get("/api/seances")).json() == []
        assert (await other_stu_client.get(f"/api/seances/{seance_id}")).status_code == 403
        assert (await other_stu_client.get(f"/api/seances/{seance_id}/pdf")).status_code == 403
        assert (
            await other_stu_client.post(
                f"/api/seances/{seance_id}/discuss",
                json={"message": "Intrus"},
            )
        ).status_code == 403

    # 4. Unassigned teacher cannot see class, create seance, or delete prof's seance
    async with AsyncClient(transport=transport, base_url="http://test") as other_client:
        assert (
            await other_client.post(
                "/api/auth/login",
                json={"identifier": "other.prof@ecole.ma", "password": "password123"},
            )
        ).status_code == 200
        assert (await other_client.get("/api/classes")).json() == []
        assert (
            await other_client.post(
                "/api/seances",
                json={"class_id": cls_data["id"], "title": "Unauthorized"},
            )
        ).status_code == 403
        assert (await other_client.delete(f"/api/seances/{seance_id}")).status_code == 403

    # 5. Owning teacher can delete their own seance
    async with AsyncClient(transport=transport, base_url="http://test") as teach_client2:
        assert (
            await teach_client2.post(
                "/api/auth/login",
                json={"identifier": "prof@ecole.ma", "password": "password123"},
            )
        ).status_code == 200
        assert len((await teach_client2.get("/api/classes")).json()) == 1
        del_res = await teach_client2.delete(f"/api/seances/{seance_id}")
        assert del_res.status_code == 200
        assert (await teach_client2.get(f"/api/seances/{seance_id}")).status_code == 404


@pytest.mark.asyncio
async def test_seance_works_without_camera_and_starts_camera_on_demand():
    class _OfflineTrackableCamera:
        def __init__(self):
            self.started = False
            self.retry_called = False

        def start(self) -> None:
            self.started = True

        def retry_now(self) -> None:
            self.started = True
            self.retry_called = True

        def latest_jpeg(self) -> bytes | None:
            return None

        def status(self) -> CameraStatus:
            return CameraStatus(
                state=CameraState.RECONNECTING if self.started else CameraState.STOPPED,
                source="http://127.0.0.1:1/video",
                fps=0.0,
                width=0,
                height=0,
                last_frame_at=None,
                error_message="Caméra non disponible (http://127.0.0.1:1/video)"
                if self.started
                else None,
            )

    offline_cam = _OfflineTrackableCamera()
    set_frame_provider(offline_cam)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as admin_client:
        await _login_as_admin(admin_client)

        assert not offline_cam.started
        assert (await admin_client.get("/api/video/stream")).status_code == 503

        teach = (
            await admin_client.post(
                "/api/auth/users",
                json={
                    "first_name": "Nadia",
                    "last_name": "Alami",
                    "matricule": "PROF-701",
                    "email": "nadia@ecole.ma",
                    "password": "password123",
                    "birthdate": "1985-03-20",
                    "adresse": "Rabat",
                    "role": "teacher",
                },
            )
        ).json()
        cls = (
            await admin_client.post(
                "/api/classes",
                json={
                    "year": 4,
                    "specialite": "cybersecurity",
                    "group_name": "G2",
                    "student_ids": [],
                    "teacher_ids": [teach["id"]],
                },
            )
        ).json()

    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        assert (
            await teach_client.post(
                "/api/auth/login",
                json={"identifier": "PROF-701", "password": "password123"},
            )
        ).status_code == 200

        # Still stopped before creating or opening any seance
        assert not offline_cam.started

        seance_res = await teach_client.post(
            "/api/seances",
            json={"class_id": cls["id"], "title": "Séance sans caméra"},
        )
        assert seance_res.status_code == 201
        seance_id = seance_res.json()["id"]
        assert offline_cam.started

        # Teacher can still chat normally with agents when camera is unavailable
        chat_res = await teach_client.post(
            f"/api/seances/{seance_id}/chat",
            json={"message": "Explique le chiffrement asymétrique"},
        )
        assert chat_res.status_code == 200

        conn_res = await teach_client.post("/api/video/connect")
        assert conn_res.status_code == 200
        assert offline_cam.retry_called
        assert conn_res.json()["error_message"]


@pytest.mark.asyncio
async def test_board_extraction_structures_into_vector_db_and_powers_agent_discussion():
    MockLlmClient.recorded_prompts.clear()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as admin_client:
        await _login_as_admin(admin_client)
        teach = (
            await admin_client.post(
                "/api/auth/users",
                json={
                    "first_name": "Karim",
                    "last_name": "Mansouri",
                    "matricule": "PROF-801",
                    "email": "karim@ecole.ma",
                    "password": "password123",
                    "birthdate": "1983-09-10",
                    "adresse": "Rabat",
                    "role": "teacher",
                },
            )
        ).json()
        cls = (
            await admin_client.post(
                "/api/classes",
                json={
                    "year": 5,
                    "specialite": "ai_data",
                    "group_name": "G1",
                    "student_ids": [],
                    "teacher_ids": [teach["id"]],
                },
            )
        ).json()

    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        assert (
            await teach_client.post(
                "/api/auth/login",
                json={"identifier": "PROF-801", "password": "password123"},
            )
        ).status_code == 200

        seance_res = await teach_client.post(
            "/api/seances",
            json={"class_id": cls["id"], "title": "Optimisation Convexe"},
        )
        assert seance_res.status_code == 201
        seance_id = seance_res.json()["id"]

        # 1. Manual OCR triggers RealtimeOcrService -> SeanceService.on_board_ocr_update -> structured chunks
        assert (await teach_client.post("/api/sessions/current/ocr-now")).status_code == 200

        # 2. Manual board ingest adds another structured section & deduplicates repeated ingests
        raw_board = (
            "Théorème de Gradient\n"
            "La direction opposée au gradient minimise localement f(x).\n"
            "x_{k+1} = x_k - eta * grad(f(x_k))"
        )
        ing1 = await teach_client.post(
            f"/api/seances/{seance_id}/board-ingest",
            json={"raw_text": raw_board},
        )
        assert ing1.status_code == 200
        chunks_1 = ing1.json()["chunks"]
        count_after_ing1 = len(chunks_1)
        assert count_after_ing1 >= 2

        # Duplicate ingest must NOT create duplicate chunks in vector DB
        ing2 = await teach_client.post(
            f"/api/seances/{seance_id}/board-ingest",
            json={"raw_text": raw_board},
        )
        assert ing2.status_code == 200
        assert len(ing2.json()["chunks"]) == count_after_ing1

        listed = await teach_client.get(f"/api/seances/{seance_id}/board-chunks")
        assert listed.status_code == 200
        listed_data = listed.json()
        assert len(listed_data) == count_after_ing1
        assert any(c["section_title"] == "Théorème de Gradient" for c in listed_data)
        grad_chunk = next(c for c in listed_data if c["section_title"] == "Théorème de Gradient")
        assert grad_chunk["chunk_type"] in ("definition", "formula")
        assert any("x_{k+1}" in f for f in grad_chunk["formulas"])

        # 3. Vector search returns chunk metadata
        search_res = await teach_client.get(
            f"/api/seances/{seance_id}/memory/search",
            params={"q": "gradient x_{k+1}"},
        )
        assert search_res.status_code == 200
        assert any(hit.get("metadata", {}).get("section_title") == "Théorème de Gradient" for hit in search_res.json())

        # 4. Discussion with LiveAgent receives structured `[Tableau · ...]` RAG context from vector DB
        chat_res = await teach_client.post(
            f"/api/seances/{seance_id}/chat",
            json={"message": "Explique la formule du Théorème de Gradient"},
        )
        assert chat_res.status_code == 200
        assert MockLlmClient.recorded_prompts
        last_prompt = MockLlmClient.recorded_prompts[-1]
        assert "[Tableau ·" in last_prompt
        assert "Théorème de Gradient" in last_prompt


@pytest.mark.asyncio
async def test_teacher_can_add_to_summary_from_chat_and_upload_file_or_image():
    MockLlmClient.recorded_prompts.clear()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as admin_client:
        await _login_as_admin(admin_client)
        teach = (
            await admin_client.post(
                "/api/auth/users",
                json={
                    "first_name": "Salma",
                    "last_name": "Berrada",
                    "matricule": "PROF-901",
                    "email": "salma@ecole.ma",
                    "password": "password123",
                    "birthdate": "1986-04-12",
                    "adresse": "Rabat",
                    "role": "teacher",
                },
            )
        ).json()
        cls = (
            await admin_client.post(
                "/api/classes",
                json={
                    "year": 5,
                    "specialite": "ai_data",
                    "group_name": "G1",
                    "student_ids": [],
                    "teacher_ids": [teach["id"]],
                },
            )
        ).json()

    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        assert (
            await teach_client.post(
                "/api/auth/login",
                json={"identifier": "PROF-901", "password": "password123"},
            )
        ).status_code == 200

        seance_id = (
            await teach_client.post(
                "/api/seances",
                json={"class_id": cls["id"], "title": "CNN Avancé"},
            )
        ).json()["id"]

        # 1. Add content to summary directly from chat
        add_chat = await teach_client.post(
            f"/api/seances/{seance_id}/chat",
            json={
                "message": "Ajoute au résumé : Le padding conserve la dimension spatiale.",
                "add_to_summary": True,
            },
        )
        assert add_chat.status_code == 200
        assert add_chat.json()["seance"]["has_pdf"] is True
        assert any("padding" in c["content"].lower() for c in add_chat.json()["board_chunks"])

        # 2. Upload a text file and merge it into the summary & vector DB
        txt_bytes = b"Architecture ResNet\nLes connexions residuelles evitent le vanishing gradient."
        up_txt = await teach_client.post(
            f"/api/seances/{seance_id}/chat-upload",
            data={"message": "Ajoute ces notes au résumé", "add_to_summary": "true"},
            files={"file": ("notes_resnet.txt", txt_bytes, "text/plain")},
        )
        assert up_txt.status_code == 200
        up_txt_data = up_txt.json()
        assert up_txt_data["attachment_name"] == "notes_resnet.txt"
        assert up_txt_data["seance"]["has_pdf"] is True
        assert any("notes_resnet.txt" in c["content"] or "ResNet" in c["content"] for c in up_txt_data["board_chunks"])

        # 3. Upload an image and run OCR -> vector DB -> summary PDF update
        ok, buf = cv2.imencode(".jpg", np.zeros((48, 48, 3), dtype=np.uint8))
        assert ok
        up_img = await teach_client.post(
            f"/api/seances/{seance_id}/chat-upload",
            data={"message": "", "add_to_summary": "true"},
            files={"file": ("tableau_bonus.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert up_img.status_code == 200
        assert up_img.json()["attachment_name"] == "tableau_bonus.jpg"
        assert any("ANALYSE NUMERIQUE" in c["content"] for c in up_img.json()["board_chunks"])


@pytest.mark.asyncio
async def test_teacher_can_switch_camera_source_usb_and_wifi():
    class _SwitchableMockCamera:
        def __init__(self):
            self.source = "usb_tethering"
            self.mode = "usb_tethering"

        def start(self) -> None:
            pass

        def retry_now(self) -> None:
            pass

        def set_source(self, source: str, fallback_source: str | None = None) -> None:
            self.source = source
            self.mode = "usb_tethering" if source == "usb_tethering" else "direct"

        def connection_info(self) -> dict:
            return {"configured_source": self.source, "mode": self.mode}

        def latest_jpeg(self) -> bytes | None:
            return None

        def status(self) -> CameraStatus:
            return CameraStatus(
                state=CameraState.RECONNECTING,
                source=self.source,
                fps=0.0,
                width=0,
                height=0,
                error_message=None,
            )

    set_frame_provider(_SwitchableMockCamera())
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as admin_client:
        await _login_as_admin(admin_client)
        await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Youssef",
                "last_name": "Kettani",
                "matricule": "PROF-950",
                "email": "youssef@ecole.ma",
                "password": "password123",
                "birthdate": "1984-01-15",
                "adresse": "Rabat",
                "role": "teacher",
            },
        )
        await admin_client.post(
            "/api/auth/users",
            json={
                "first_name": "Hiba",
                "last_name": "Amrani",
                "matricule": "ETU-950",
                "email": "hiba@ecole.ma",
                "password": "password123",
                "birthdate": "2003-01-15",
                "adresse": "Rabat",
                "role": "student",
            },
        )

    async with AsyncClient(transport=transport, base_url="http://test") as stu_client:
        assert (
            await stu_client.post(
                "/api/auth/login",
                json={"identifier": "ETU-950", "password": "password123"},
            )
        ).status_code == 200
        assert (
            await stu_client.post("/api/video/source", json={"source": "usb_tethering"})
        ).status_code == 403

    async with AsyncClient(transport=transport, base_url="http://test") as teach_client:
        assert (
            await teach_client.post(
                "/api/auth/login",
                json={"identifier": "PROF-950", "password": "password123"},
            )
        ).status_code == 200

        st0 = await teach_client.get("/api/video/status")
        assert st0.status_code == 200
        assert st0.json()["mode"] == "usb_tethering"

        sw = await teach_client.post(
            "/api/video/source",
            json={"source": "http://127.0.0.1:8080/video"},
        )
        assert sw.status_code == 200
        assert sw.json()["configured_source"] == "http://127.0.0.1:8080/video"
        assert sw.json()["mode"] == "direct"


@pytest.mark.asyncio
async def test_static_frontend_mount():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/")

    # If frontend/dist is built, root should serve index.html with 200
    assert res.status_code == 200
    assert "<html" in res.text.lower() or "<!doctype html" in res.text.lower()
