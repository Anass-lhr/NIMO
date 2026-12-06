"""Unit tests for Classroom entity, ClassroomService, AgentOrchestrator, and PDF exporter."""

import json
from datetime import date
from pathlib import Path

import pytest
from app.application.agents.orchestrator import AgentOrchestrator
from app.application.dto import OcrLineDTO
from app.application.pipeline.board_structurer import BoardStructurer
from app.application.use_cases.auth_service import AuthService
from app.application.use_cases.classroom_service import ClassroomService
from app.domain.entities.classroom import Classroom, Specialite
from app.domain.entities.seance import VectorMemoryItem
from app.domain.entities.user import UserRole
from app.domain.errors import ValidationError
from app.infrastructure.ai.gemini_embeddings import EMBEDDING_DIM, GeminiEmbeddingClient
from app.infrastructure.auth.security import Hs256TokenService, ScryptPasswordHasher
from app.infrastructure.pdf.summary_pdf import ReportLabPdfExporter, format_inline_markdown
from app.infrastructure.persistence.classroom_repository import (
    PgVectorMemoryRepository,
    SqlClassroomRepository,
)
from app.infrastructure.persistence.database import create_session_factory
from app.infrastructure.persistence.user_repository import SqlUserRepository


class _StubLlmClient:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.calls.append((system_prompt, user_prompt))
        lower = system_prompt.lower()
        if "styleagent" in lower:
            return json.dumps(
                {
                    "feedback": "Adapté à la 5ème année AI & Data.",
                    "revised_markdown": "# Cours CNN\n\n## 1. Architecture\n- Couches de convolution et pooling.",
                }
            )
        if "qaagent" in lower:
            return json.dumps(
                {
                    "qa_notes": "Formules et définitions validées.",
                    "final_markdown": "# Cours CNN Validé\n\n## 1. Architecture\n- Couches de convolution, ReLU et pooling < 5.",
                }
            )
        if "summaryagent" in lower:
            return "# Brouillon CNN\n\n- Convolution"
        return "Réponse LiveAgent : La couche de pooling réduit la dimension spatiale."


def test_classroom_entity_validation():
    cls = Classroom(
        id=None,
        year=5,
        specialite=Specialite.AI_DATA,
        group_name=" G1 ",
        student_ids=[1, 2, 1, 3],
    )
    assert cls.group_name == "G1"
    assert cls.student_ids == [1, 2, 3]
    assert cls.label == "5ème année — AI & Data (G1)"

    with pytest.raises(ValidationError):
        Classroom(id=None, year=0, specialite=Specialite.DEVELOPEMENT)

    with pytest.raises(ValidationError):
        Classroom(id=None, year=6, specialite=Specialite.CYBERSECURITY)


def test_classroom_service_validates_student_roles(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'classes_unit.db').as_posix()}"
    sf = create_session_factory(db_url)
    user_repo = SqlUserRepository(sf)
    cls_repo = SqlClassroomRepository(sf)

    auth = AuthService(
        user_repo=user_repo,
        password_hasher=ScryptPasswordHasher(),
        token_service=Hs256TokenService("test-secret", 24),
    )
    stu, _ = auth.register(
        first_name="Amina",
        last_name="Bennani",
        email="amina@ecole.ma",
        password="password123",
        birthdate=date(2002, 5, 1),
        adresse="Rabat",
        role=UserRole.STUDENT,
        matricule="ETU-10",
        allow_admin=False,
    )
    teach, _ = auth.register(
        first_name="Omar",
        last_name="Alaoui",
        email="omar@ecole.ma",
        password="password123",
        birthdate=date(1980, 3, 12),
        adresse="Rabat",
        role=UserRole.TEACHER,
        matricule="PROF-10",
        allow_admin=False,
    )

    service = ClassroomService(classroom_repo=cls_repo, user_repo=user_repo)

    # Assigning a teacher ID as a student must fail
    with pytest.raises(ValidationError):
        service.create_class(
            year=4,
            specialite=Specialite.CYBERSECURITY,
            group_name="G1",
            student_ids=[teach.id],
        )

    # Assigning a student ID as a teacher must fail
    with pytest.raises(ValidationError):
        service.create_class(
            year=4,
            specialite=Specialite.CYBERSECURITY,
            group_name="G1",
            teacher_ids=[stu.id],
        )

    created = service.create_class(
        year=5,
        specialite=Specialite.AI_DATA,
        group_name="G2",
        student_ids=[stu.id],
        teacher_ids=[teach.id],
    )
    assert created.id is not None
    assert created.student_ids == [stu.id]
    assert created.teacher_ids == [teach.id]
    assert len(service.list_classes_for_student(stu.id)) == 1
    assert len(service.list_classes_for_teacher(teach.id)) == 1

    updated = service.update_class_teachers(created.id, [])
    assert updated is not None and updated.teacher_ids == []
    assert len(service.list_classes_for_teacher(teach.id)) == 0
    assert service.delete_class(created.id) is True


def test_agent_orchestrator_live_and_summary_pipeline():
    llm = _StubLlmClient()
    orchestrator = AgentOrchestrator(llm)

    # 1. Normal question routes to LiveAgent (1 call)
    live_res = orchestrator.handle_message(
        message="Peux-tu expliquer le max pooling ?",
        board_transcript="CNN: Convolution + Max Pooling 2x2",
        class_label="5ème année — AI & Data (G1)",
        year=5,
        specialite="ai_data",
        history=[],
    )
    assert live_res.agent_name == "live_agent"
    assert "pooling" in live_res.reply.lower()
    assert live_res.summary_markdown is None
    assert len(llm.calls) == 1

    # 2. Summary intent triggers SummaryAgent -> StyleAgent -> QaAgent (3 calls)
    sum_res = orchestrator.handle_message(
        message="Génère la fiche PDF",
        board_transcript="CNN: Convolution + Max Pooling 2x2",
        class_label="5ème année — AI & Data (G1)",
        year=5,
        specialite="ai_data",
        history=[],
        force_summary=True,
    )
    assert sum_res.agent_name == "orchestrator (summary -> style -> qa)"
    assert sum_res.summary_markdown is not None and "Cours CNN Validé" in sum_res.summary_markdown
    assert sum_res.style_feedback == "Adapté à la 5ème année AI & Data."
    assert sum_res.qa_notes == "Formules et définitions validées."
    assert len(llm.calls) == 4  # 1 + 3

    # 3. Extract NIMO board commands
    cmds = orchestrator.extract_nimo_commands("Intro CNN\nNIMO: résume le théorème\nSuite")
    assert cmds == ["résume le théorème"]


def test_pdf_exporter_creates_valid_pdf_with_xml_chars(tmp_path):
    exporter = ReportLabPdfExporter(output_dir=tmp_path)
    out = exporter.export_summary(
        seance_id=7,
        title="Algèbre & Complexité <O(n)>",
        class_label="4ème année — Développement (G1)",
        markdown_content="# Titre\n\n## Complexité\n- Cas moyen : x < 5 & y > 2",
    )
    pdf_file = Path(out)
    assert pdf_file.exists()
    assert pdf_file.stat().st_size > 500
    assert pdf_file.read_bytes().startswith(b"%PDF")


def test_vector_memory_repository_and_semantic_search(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'vector_unit.db').as_posix()}"
    sf = create_session_factory(db_url)
    user_repo = SqlUserRepository(sf)
    cls_repo = SqlClassroomRepository(sf)
    vec_repo = PgVectorMemoryRepository(sf)
    emb = GeminiEmbeddingClient(api_key=None)

    assert emb.dimension == EMBEDDING_DIM == 768

    auth = AuthService(
        user_repo=user_repo,
        password_hasher=ScryptPasswordHasher(),
        token_service=Hs256TokenService("vec-secret", 24),
    )
    teach, _ = auth.register(
        first_name="Nabil",
        last_name="Prof",
        email="nabil@ecole.ma",
        password="password123",
        birthdate=date(1985, 2, 2),
        adresse="Rabat",
        role=UserRole.TEACHER,
        matricule="PROF-99",
        allow_admin=False,
    )
    cls = cls_repo.create(
        Classroom(id=None, year=5, specialite=Specialite.AI_DATA, group_name="G1", student_ids=[])
    )
    from app.domain.entities.seance import Seance
    from app.infrastructure.persistence.classroom_repository import SqlSeanceRepository

    seance = SqlSeanceRepository(sf).create(
        Seance(id=None, title="Deep Learning", class_id=cls.id, teacher_id=teach.id)
    )

    texts = [
        ("board_extract", "Réseaux de neurones convolutifs CNN et couche de pooling 2x2"),
        ("board_chunk", "### Réseaux CNN\nCouche de pooling 2x2"),
        ("board_extract", "Chiffrement asymétrique RSA avec clés publique et privée"),
        ("agent_reply", "Le pooling réduit la taille spatiale des cartes de caractéristiques CNN."),
    ]
    for source_type, txt in texts:
        meta = (
            {"section_title": "Réseaux CNN", "chunk_type": "section", "formulas": ["P = max(X)"]}
            if source_type == "board_chunk"
            else {}
        )
        vec_repo.add(
            VectorMemoryItem(
                id=None,
                seance_id=seance.id,
                class_id=cls.id,
                source_type=source_type,
                content=txt,
                embedding=emb.embed(txt),
                agent_name="live_agent" if source_type == "agent_reply" else None,
                metadata=meta,
            )
        )

    hits = vec_repo.search_similar(
        seance_id=seance.id,
        query_embedding=emb.embed("Comment fonctionne le pooling dans les CNN ?"),
        top_k=2,
    )
    assert len(hits) == 2
    assert any("pooling" in h.content.lower() for h in hits)

    chunk_hits = vec_repo.search_similar(
        seance_id=seance.id,
        query_embedding=emb.embed("pooling CNN"),
        top_k=2,
        source_types=["board_chunk"],
    )
    assert len(chunk_hits) == 1
    assert chunk_hits[0].metadata["section_title"] == "Réseaux CNN"
    assert chunk_hits[0].metadata["formulas"] == ["P = max(X)"]

    latest_board = vec_repo.latest_by_source(seance.id, "board_extract")
    assert latest_board is not None
    assert "RSA" in latest_board.content


def test_board_structurer_extracts_sections_formulas_and_types():
    lines = [
        OcrLineDTO(text="CHAPITRE 2 : DESCENTE DE GRADIENT", order_index=0, kind="title", confidence="high"),
        OcrLineDTO(text="Objectif : minimiser la fonction de perte J(theta).", order_index=1, kind="text", confidence="high"),
        OcrLineDTO(text="theta = theta - alpha * grad(J)", order_index=2, kind="formula", confidence="high"),
        OcrLineDTO(text="Exercice 1 : Calculer le pas optimal", order_index=3, kind="title", confidence="high"),
        OcrLineDTO(text="Comparer alpha = 0.1 et alpha = 0.01 sur 5 itérations.", order_index=4, kind="text", confidence="high"),
        OcrLineDTO(text="NIMO: explique l'exercice 1", order_index=5, kind="text", confidence="high"),
    ]
    capture = BoardStructurer.structure(
        "\n".join(l.text for l in lines),
        lines=lines,
    )

    assert len(capture.chunks) == 2
    assert capture.chunks[0].title == "CHAPITRE 2 : DESCENTE DE GRADIENT"
    assert capture.chunks[0].chunk_type == "formula"
    assert "theta = theta - alpha * grad(J)" in capture.chunks[0].formulas
    assert "alpha" in capture.chunks[0].key_concepts or "descente" in [c.lower() for c in capture.chunks[0].key_concepts]
    assert "NIMO:" not in capture.cleaned_markdown

    assert capture.chunks[1].title == "Exercice 1 : Calculer le pas optimal"
    assert capture.chunks[1].chunk_type == "exercise"


def test_format_inline_markdown_compiles_bold_italic_code_and_escapes_xml():
    raw = "**Fiche de cours** avec *emphase*, `x < 5 & y > 2` et $f(x) = x^2$."
    rendered = format_inline_markdown(raw)
    assert "**" not in rendered
    assert "<b>Fiche de cours</b>" in rendered
    assert "<i>emphase</i>" in rendered
    assert '<font name="Courier">x &lt; 5 &amp; y &gt; 2</font>' in rendered
    assert "$" not in rendered


def test_orchestrator_add_to_summary_merges_existing_summary():
    llm = _StubLlmClient()
    orchestrator = AgentOrchestrator(llm)

    res = orchestrator.handle_message(
        message="Ajoute au résumé : le stride réduit la taille de sortie",
        board_transcript="CNN : Convolution",
        class_label="5ème année — AI & Data (G1)",
        year=5,
        specialite="ai_data",
        history=[],
        existing_summary="# Cours CNN\n## 1. Bases\n- Convolution",
        extra_source_context="Le stride S divise la résolution par S.",
    )
    assert res.agent_name == "orchestrator (summary -> style -> qa)"
    assert res.summary_markdown is not None
    # SummaryAgent received existing_summary and QA received extra_source_context
    summary_prompt = llm.calls[0][1]
    qa_prompt = llm.calls[2][1]
    assert "# Cours CNN" in summary_prompt
    assert "Le stride S divise la résolution par S." in qa_prompt
