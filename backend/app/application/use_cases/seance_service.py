"""Teaching séance lifecycle, vector memory RAG, multi-agent chat, PDF summary & recording."""

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from app.application.agents.orchestrator import AgentOrchestrator
from app.domain.entities.classroom import Classroom
from app.domain.entities.seance import (
    AgentRunResult,
    Seance,
    SeanceMessage,
    VectorMemoryItem,
)
from app.domain.entities.user import User, UserRole
from app.domain.errors import AuthorizationError, ValidationError
from app.domain.ports.ai import EmbeddingClient, PdfExporter, VideoRecorder
from app.domain.ports.classroom import (
    ClassroomRepository,
    SeanceRepository,
    VectorMemoryRepository,
)

logger = logging.getLogger(__name__)

_SOURCE_TO_SENDER = {
    "teacher_message": "teacher",
    "teacher_reply": "teacher",
    "student_message": "student",
    "board_command": "board_command",
    "agent_reply": "assistant",
}


class SeanceService:
    """Coordinates teacher séances, vector memory storage/RAG, multi-agent chat, and student files."""

    def __init__(
        self,
        seance_repo: SeanceRepository,
        classroom_repo: ClassroomRepository,
        vector_memory: VectorMemoryRepository,
        embedding_client: EmbeddingClient,
        orchestrator: AgentOrchestrator,
        pdf_exporter: PdfExporter,
        video_recorder: VideoRecorder,
    ):
        self._seance_repo = seance_repo
        self._classroom_repo = classroom_repo
        self._vector_memory = vector_memory
        self._embedding_client = embedding_client
        self._orchestrator = orchestrator
        self._pdf_exporter = pdf_exporter
        self._video_recorder = video_recorder

        self._lock = threading.Lock()
        self._active_seance_id: int | None = None
        self._seen_commands: dict[int, set[str]] = {}

    def _get_class_context(self, class_id: int) -> tuple[Classroom | None, str, int, str]:
        cls = self._classroom_repo.get_by_id(class_id)
        if cls is None:
            return None, f"Classe #{class_id}", 3, "developement"
        return cls, cls.label, cls.year, str(cls.specialite)

    def _store_vector_item(
        self,
        *,
        seance_id: int,
        class_id: int,
        source_type: str,
        content: str,
        agent_name: str | None = None,
    ) -> VectorMemoryItem:
        vector = self._embedding_client.embed(content)
        item = VectorMemoryItem(
            id=None,
            seance_id=seance_id,
            class_id=class_id,
            source_type=source_type,
            content=content,
            embedding=vector,
            agent_name=agent_name,
            created_at=datetime.now(),
        )
        return self._vector_memory.add(item)

    def _load_seance_messages(self, seance_id: int) -> list[SeanceMessage]:
        items = self._vector_memory.list_by_seance(
            seance_id,
            source_types=[
                "teacher_message",
                "teacher_reply",
                "student_message",
                "board_command",
                "agent_reply",
            ],
        )
        return [
            SeanceMessage(
                id=it.id,
                seance_id=it.seance_id,
                sender=_SOURCE_TO_SENDER.get(it.source_type, "assistant"),
                agent_name=it.agent_name,
                content=it.content,
                created_at=it.created_at,
            )
            for it in items
        ]

    def _latest_board_text(self, seance_id: int) -> str:
        latest = self._vector_memory.latest_by_source(seance_id, "board_extract")
        return latest.content if latest is not None else ""

    def _retrieve_rag_context(self, seance_id: int, query_text: str, top_k: int = 6) -> str:
        query_vec = self._embedding_client.embed(query_text)
        hits = self._vector_memory.search_similar(
            seance_id=seance_id,
            query_embedding=query_vec,
            top_k=top_k,
        )
        if not hits:
            return ""
        return "\n".join(f"[{h.source_type}] {h.content}" for h in hits)

    def _hydrate_seance(self, seance: Seance) -> Seance:
        if seance.id is not None:
            seance.board_transcript = self._latest_board_text(seance.id)
        return seance

    def create_seance(
        self,
        *,
        teacher_id: int,
        class_id: int,
        title: str | None = None,
        acting_role: UserRole = UserRole.TEACHER,
    ) -> tuple[Seance, Classroom]:
        cls = self._classroom_repo.get_by_id(class_id)
        if cls is None:
            raise ValidationError("Classe introuvable")
        if acting_role == UserRole.TEACHER and teacher_id not in cls.teacher_ids:
            raise AuthorizationError("Cette classe n'est pas assignée à cet enseignant")

        final_title = (title or "").strip() or f"Séance — {cls.label}"
        seance = Seance(
            id=None,
            title=final_title,
            class_id=class_id,
            teacher_id=teacher_id,
            status="active",
            created_at=datetime.now(),
        )
        created = self._seance_repo.create(seance)
        with self._lock:
            self._active_seance_id = created.id
            if created.id is not None:
                self._seen_commands.setdefault(created.id, set())
        return created, cls

    def set_active_seance(self, seance_id: int) -> tuple[Seance, Classroom | None]:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")
        with self._lock:
            self._active_seance_id = seance.id
        cls = self._classroom_repo.get_by_id(seance.class_id)
        return self._hydrate_seance(seance), cls

    def get_seance_detail(
        self,
        seance_id: int,
        acting_user: User,
    ) -> tuple[Seance, Classroom | None, list[SeanceMessage]]:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")

        cls = self._classroom_repo.get_by_id(seance.class_id)
        if acting_user.role == UserRole.STUDENT:
            assert acting_user.id is not None
            enrolled = cls is not None and acting_user.id in cls.student_ids
            if not enrolled:
                raise AuthorizationError("Vous n'êtes pas inscrit dans cette classe")

        self._hydrate_seance(seance)
        messages = self._load_seance_messages(seance_id)
        return seance, cls, messages

    def assert_can_download_pdf(self, seance_id: int, acting_user: User) -> Seance:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")

        cls = self._classroom_repo.get_by_id(seance.class_id)
        if acting_user.role == UserRole.STUDENT:
            assert acting_user.id is not None
            enrolled = cls is not None and acting_user.id in cls.student_ids
            if not enrolled or not seance.published_to_students:
                raise AuthorizationError("Ce fichier n'est pas encore publié pour votre classe")

        return self._hydrate_seance(seance)

    def list_seances_for_user(self, user: User) -> list[tuple[Seance, Classroom | None]]:
        if user.role == UserRole.ADMINISTRATOR:
            seances = self._seance_repo.list_all()
        elif user.role == UserRole.TEACHER:
            assert user.id is not None
            seances = self._seance_repo.list_by_teacher(user.id)
        else:
            assert user.id is not None
            classes = self._classroom_repo.list_for_student(user.id)
            class_ids = [c.id for c in classes if c.id is not None]
            seances = self._seance_repo.list_for_classes(class_ids)

        cls_cache: dict[int, Classroom | None] = {}
        result: list[tuple[Seance, Classroom | None]] = []
        for s in seances:
            if s.class_id not in cls_cache:
                cls_cache[s.class_id] = self._classroom_repo.get_by_id(s.class_id)
            result.append((self._hydrate_seance(s), cls_cache[s.class_id]))
        return result

    def send_chat(
        self,
        *,
        seance_id: int,
        message: str,
        force_summary: bool = False,
    ) -> tuple[SeanceMessage, SeanceMessage, AgentRunResult, Seance]:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")

        clean_msg = (message or "").strip()
        if not clean_msg and not force_summary:
            raise ValidationError("Le message ne peut pas être vide")

        prompt_text = clean_msg or "Génère la fiche de cours finale validée pour les étudiants."
        with self._lock:
            self._active_seance_id = seance.id

        history = self._load_seance_messages(seance_id)
        board_text = self._latest_board_text(seance_id)
        rag_context = self._retrieve_rag_context(seance_id, prompt_text, top_k=6)

        stored_user = self._store_vector_item(
            seance_id=seance_id,
            class_id=seance.class_id,
            source_type="teacher_message",
            content=prompt_text,
        )
        user_msg = SeanceMessage(
            id=stored_user.id,
            seance_id=seance_id,
            sender="teacher",
            content=stored_user.content,
            created_at=stored_user.created_at,
        )

        _, class_label, year, specialite = self._get_class_context(seance.class_id)
        run_res = self._orchestrator.handle_message(
            message=prompt_text,
            board_transcript=board_text,
            class_label=class_label,
            year=year,
            specialite=specialite,
            history=history,
            retrieved_context=rag_context,
            force_summary=force_summary,
        )

        if run_res.summary_markdown:
            seance.summary_markdown = run_res.summary_markdown
            seance.summary_pdf_path = self._pdf_exporter.export_summary(
                seance_id=seance_id,
                title=seance.title,
                class_label=class_label,
                markdown_content=run_res.summary_markdown,
            )
            seance = self._seance_repo.update(seance)

        stored_reply = self._store_vector_item(
            seance_id=seance_id,
            class_id=seance.class_id,
            source_type="agent_reply",
            content=run_res.reply,
            agent_name=run_res.agent_name,
        )
        assistant_msg = SeanceMessage(
            id=stored_reply.id,
            seance_id=seance_id,
            sender="assistant",
            agent_name=stored_reply.agent_name,
            content=stored_reply.content,
            created_at=stored_reply.created_at,
        )
        seance.board_transcript = board_text
        return user_msg, assistant_msg, run_res, seance

    def generate_summary(self, seance_id: int) -> tuple[AgentRunResult, Seance]:
        _, _, run_res, seance = self.send_chat(
            seance_id=seance_id,
            message="Génère la fiche de cours finale (Summary -> Style -> QA) pour les étudiants.",
            force_summary=True,
        )
        return run_res, seance

    def set_published(self, seance_id: int, published: bool) -> Seance:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")
        if published and not seance.summary_markdown:
            raise ValidationError("Générez d'abord la fiche récapitulative avant de la publier")
        seance.published_to_students = bool(published)
        updated = self._seance_repo.update(seance)
        return self._hydrate_seance(updated)

    def start_recording(self, seance_id: int) -> dict[str, Any]:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")
        with self._lock:
            self._active_seance_id = seance.id
        video_path = self._video_recorder.start_recording(seance_id)
        seance.video_path = video_path
        seance.status = "recording"
        self._seance_repo.update(seance)
        return self._video_recorder.status()

    def stop_recording(self, seance_id: int) -> dict[str, Any]:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")
        saved_path = self._video_recorder.stop_recording()
        if saved_path:
            seance.video_path = saved_path
        seance.status = "active"
        self._seance_repo.update(seance)
        return self._video_recorder.status()

    def recording_status(self) -> dict[str, Any]:
        return self._video_recorder.status()

    def delete_seance(self, seance_id: int, acting_user: User) -> bool:
        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            return False

        if acting_user.role == UserRole.STUDENT:
            raise AuthorizationError("Action non autorisée")
        if acting_user.role == UserRole.TEACHER and seance.teacher_id != acting_user.id:
            raise AuthorizationError("Vous ne pouvez supprimer que vos propres séances")

        rec_status = self._video_recorder.status()
        if rec_status.get("recording") and rec_status.get("seance_id") == seance_id:
            self._video_recorder.stop_recording()

        with self._lock:
            if self._active_seance_id == seance_id:
                self._active_seance_id = None
            self._seen_commands.pop(seance_id, None)

        if seance.summary_pdf_path:
            try:
                Path(seance.summary_pdf_path).unlink(missing_ok=True)
            except OSError:
                pass

        return self._seance_repo.delete(seance_id)

    def post_discussion_message(
        self,
        *,
        seance_id: int,
        acting_user: User,
        message: str,
    ) -> tuple[SeanceMessage, int]:
        clean_msg = (message or "").strip()
        if not clean_msg:
            raise ValidationError("Le message ne peut pas être vide")

        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            raise ValidationError("Séance introuvable")

        cls = self._classroom_repo.get_by_id(seance.class_id)
        assert acting_user.id is not None

        if acting_user.role == UserRole.STUDENT:
            enrolled = cls is not None and acting_user.id in cls.student_ids
            if not enrolled:
                raise AuthorizationError("Vous n'êtes pas membre de cette séance")
            source_type = "student_message"
            sender = "student"
            author_label = f"{acting_user.first_name} {acting_user.last_name}"
        elif acting_user.role == UserRole.TEACHER:
            assigned = cls is not None and acting_user.id in cls.teacher_ids
            if seance.teacher_id != acting_user.id and not assigned:
                raise AuthorizationError("Vous n'êtes pas assigné à cette séance")
            source_type = "teacher_reply"
            sender = "teacher"
            author_label = f"Pr. {acting_user.first_name} {acting_user.last_name}"
        else:
            source_type = "teacher_reply"
            sender = "teacher"
            author_label = f"{acting_user.first_name} {acting_user.last_name}"

        stored = self._store_vector_item(
            seance_id=seance_id,
            class_id=seance.class_id,
            source_type=source_type,
            content=clean_msg,
            agent_name=author_label,
        )
        msg = SeanceMessage(
            id=stored.id,
            seance_id=seance_id,
            sender=sender,
            agent_name=stored.agent_name,
            content=stored.content,
            created_at=stored.created_at,
        )
        return msg, seance.class_id

    def search_memory(
        self,
        *,
        seance_id: int,
        query: str,
        acting_user: User,
        top_k: int = 5,
    ) -> list[VectorMemoryItem]:
        seance, _cls, _msgs = self.get_seance_detail(seance_id, acting_user=acting_user)
        assert seance.id is not None
        query_vec = self._embedding_client.embed(query)
        return self._vector_memory.search_similar(
            seance_id=seance.id,
            query_embedding=query_vec,
            top_k=top_k,
        )

    def on_board_ocr_update(self, raw_text: str) -> dict[str, Any] | None:
        """Persist board extract as a vector embedding and handle new `NIMO:` board commands."""
        with self._lock:
            seance_id = self._active_seance_id

        if seance_id is None:
            return None

        seance = self._seance_repo.get_by_id(seance_id)
        if seance is None:
            return None

        clean_text = (raw_text or "").strip()
        if clean_text:
            prev = self._vector_memory.latest_by_source(seance_id, "board_extract")
            if prev is None or prev.content.strip() != clean_text:
                self._store_vector_item(
                    seance_id=seance_id,
                    class_id=seance.class_id,
                    source_type="board_extract",
                    content=clean_text,
                )

        commands = self._orchestrator.extract_nimo_commands(clean_text)
        if not commands:
            return None

        with self._lock:
            seen = self._seen_commands.setdefault(seance_id, set())
            new_cmds = [c for c in commands if c.lower() not in seen]
            for c in new_cmds:
                seen.add(c.lower())

        if not new_cmds:
            return None

        cmd_text = new_cmds[-1]
        history = self._load_seance_messages(seance_id)
        rag_context = self._retrieve_rag_context(seance_id, cmd_text, top_k=6)

        stored_cmd = self._store_vector_item(
            seance_id=seance_id,
            class_id=seance.class_id,
            source_type="board_command",
            content=f"NIMO: {cmd_text}",
        )

        _, class_label, year, specialite = self._get_class_context(seance.class_id)
        run_res = self._orchestrator.handle_message(
            message=f"NIMO: {cmd_text}",
            board_transcript=clean_text,
            class_label=class_label,
            year=year,
            specialite=specialite,
            history=history,
            retrieved_context=rag_context,
        )

        if run_res.summary_markdown:
            seance.summary_markdown = run_res.summary_markdown
            seance.summary_pdf_path = self._pdf_exporter.export_summary(
                seance_id=seance_id,
                title=seance.title,
                class_label=class_label,
                markdown_content=run_res.summary_markdown,
            )
            self._seance_repo.update(seance)

        stored_reply = self._store_vector_item(
            seance_id=seance_id,
            class_id=seance.class_id,
            source_type="agent_reply",
            content=run_res.reply,
            agent_name=run_res.agent_name,
        )
        logger.info("Executed board command on seance %d via %s", seance_id, run_res.agent_name)
        return {
            "type": "agent_message",
            "seance_id": seance_id,
            "class_id": seance.class_id,
            "command": {
                "id": stored_cmd.id,
                "sender": "board_command",
                "content": stored_cmd.content,
            },
            "assistant": {
                "id": stored_reply.id,
                "sender": "assistant",
                "agent_name": stored_reply.agent_name,
                "content": stored_reply.content,
            },
            "has_summary": bool(seance.summary_pdf_path),
        }
