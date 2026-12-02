"""SQLAlchemy repositories for Classroom, Seance metadata, and pgvector memory."""

import math

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.domain.entities.classroom import Classroom, Specialite
from app.domain.entities.seance import Seance, VectorMemoryItem
from app.domain.errors import ValidationError
from app.infrastructure.persistence.database import (
    ClassroomORM,
    SeanceORM,
    SeanceVectorMemoryORM,
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return -1.0
    return dot / (na * nb)


class SqlClassroomRepository:
    """Implements ClassroomRepository port over SQLAlchemy (PostgreSQL / SQLite)."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self._session_factory = session_factory

    @staticmethod
    def _to_domain(row: ClassroomORM) -> Classroom:
        return Classroom(
            id=row.id,
            year=row.year,
            specialite=Specialite(row.specialite),
            group_name=row.group_name,
            student_ids=list(row.student_ids or []),
            teacher_ids=list(row.teacher_ids or []),
            created_at=row.created_at,
        )

    def create(self, classroom: Classroom) -> Classroom:
        row = ClassroomORM(
            year=classroom.year,
            specialite=str(classroom.specialite),
            group_name=classroom.group_name,
            student_ids=list(classroom.student_ids),
            teacher_ids=list(classroom.teacher_ids),
        )
        with self._session_factory() as session:
            session.add(row)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise ValidationError(
                    "Cette classe (année, spécialité, groupe) existe déjà"
                ) from exc
            session.refresh(row)
            return self._to_domain(row)

    def get_by_id(self, class_id: int) -> Classroom | None:
        with self._session_factory() as session:
            row = session.get(ClassroomORM, class_id)
            return self._to_domain(row) if row is not None else None

    def list_all(self) -> list[Classroom]:
        with self._session_factory() as session:
            stmt = select(ClassroomORM).order_by(
                ClassroomORM.year.asc(),
                ClassroomORM.specialite.asc(),
                ClassroomORM.group_name.asc(),
            )
            return [self._to_domain(r) for r in session.scalars(stmt).all()]

    def list_for_student(self, student_id: int) -> list[Classroom]:
        return [c for c in self.list_all() if student_id in c.student_ids]

    def list_for_teacher(self, teacher_id: int) -> list[Classroom]:
        return [c for c in self.list_all() if teacher_id in c.teacher_ids]

    def update_students(self, class_id: int, student_ids: list[int]) -> Classroom | None:
        with self._session_factory() as session:
            row = session.get(ClassroomORM, class_id)
            if row is None:
                return None
            row.student_ids = list(student_ids)
            session.commit()
            session.refresh(row)
            return self._to_domain(row)

    def update_teachers(self, class_id: int, teacher_ids: list[int]) -> Classroom | None:
        with self._session_factory() as session:
            row = session.get(ClassroomORM, class_id)
            if row is None:
                return None
            row.teacher_ids = list(teacher_ids)
            session.commit()
            session.refresh(row)
            return self._to_domain(row)

    def delete(self, class_id: int) -> bool:
        with self._session_factory() as session:
            row = session.get(ClassroomORM, class_id)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True


class SqlSeanceRepository:
    """Implements SeanceRepository port over SQLAlchemy (PostgreSQL / SQLite)."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self._session_factory = session_factory

    @staticmethod
    def _to_domain_seance(row: SeanceORM) -> Seance:
        return Seance(
            id=row.id,
            title=row.title,
            class_id=row.class_id,
            teacher_id=row.teacher_id,
            status=row.status,
            board_transcript="",
            summary_markdown=row.summary_markdown,
            summary_pdf_path=row.summary_pdf_path,
            video_path=row.video_path,
            published_to_students=row.published_to_students,
            created_at=row.created_at,
        )

    def create(self, seance: Seance) -> Seance:
        row = SeanceORM(
            title=seance.title,
            class_id=seance.class_id,
            teacher_id=seance.teacher_id,
            status=seance.status,
            summary_markdown=seance.summary_markdown,
            summary_pdf_path=seance.summary_pdf_path,
            video_path=seance.video_path,
            published_to_students=seance.published_to_students,
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._to_domain_seance(row)

    def delete(self, seance_id: int) -> bool:
        with self._session_factory() as session:
            row = session.get(SeanceORM, seance_id)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True

    def get_by_id(self, seance_id: int) -> Seance | None:
        with self._session_factory() as session:
            row = session.get(SeanceORM, seance_id)
            return self._to_domain_seance(row) if row is not None else None

    def list_by_teacher(self, teacher_id: int) -> list[Seance]:
        with self._session_factory() as session:
            stmt = (
                select(SeanceORM)
                .where(SeanceORM.teacher_id == teacher_id)
                .order_by(SeanceORM.created_at.desc(), SeanceORM.id.desc())
            )
            return [self._to_domain_seance(r) for r in session.scalars(stmt).all()]

    def list_all(self) -> list[Seance]:
        with self._session_factory() as session:
            stmt = select(SeanceORM).order_by(SeanceORM.created_at.desc(), SeanceORM.id.desc())
            return [self._to_domain_seance(r) for r in session.scalars(stmt).all()]

    def list_for_classes(self, class_ids: list[int]) -> list[Seance]:
        if not class_ids:
            return []
        with self._session_factory() as session:
            stmt = (
                select(SeanceORM)
                .where(SeanceORM.class_id.in_(class_ids))
                .order_by(SeanceORM.created_at.desc(), SeanceORM.id.desc())
            )
            return [self._to_domain_seance(r) for r in session.scalars(stmt).all()]

    def list_published_for_classes(self, class_ids: list[int]) -> list[Seance]:
        if not class_ids:
            return []
        with self._session_factory() as session:
            stmt = (
                select(SeanceORM)
                .where(
                    SeanceORM.published_to_students.is_(True),
                    SeanceORM.class_id.in_(class_ids),
                )
                .order_by(SeanceORM.created_at.desc(), SeanceORM.id.desc())
            )
            return [self._to_domain_seance(r) for r in session.scalars(stmt).all()]

    def update(self, seance: Seance) -> Seance:
        assert seance.id is not None
        with self._session_factory() as session:
            row = session.get(SeanceORM, seance.id)
            if row is None:
                raise ValidationError("Séance introuvable")
            row.title = seance.title
            row.status = seance.status
            row.summary_markdown = seance.summary_markdown
            row.summary_pdf_path = seance.summary_pdf_path
            row.video_path = seance.video_path
            row.published_to_students = seance.published_to_students
            session.commit()
            session.refresh(row)
            return self._to_domain_seance(row)

    def delete(self, seance_id: int) -> bool:
        with self._session_factory() as session:
            row = session.get(SeanceORM, seance_id)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True


class PgVectorMemoryRepository:
    """Implements VectorMemoryRepository using pgvector (native on Postgres, cosine fallback otherwise)."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self._session_factory = session_factory

    @staticmethod
    def _to_domain(row: SeanceVectorMemoryORM) -> VectorMemoryItem:
        return VectorMemoryItem(
            id=row.id,
            seance_id=row.seance_id,
            class_id=row.class_id,
            source_type=row.source_type,
            agent_name=row.agent_name,
            content=row.content,
            embedding=[float(v) for v in (row.embedding or [])],
            created_at=row.created_at,
        )

    def add(self, item: VectorMemoryItem) -> VectorMemoryItem:
        row = SeanceVectorMemoryORM(
            seance_id=item.seance_id,
            class_id=item.class_id,
            source_type=item.source_type,
            agent_name=item.agent_name,
            content=item.content,
            embedding=[float(v) for v in item.embedding],
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._to_domain(row)

    def list_by_seance(
        self,
        seance_id: int,
        source_types: list[str] | None = None,
    ) -> list[VectorMemoryItem]:
        with self._session_factory() as session:
            stmt = select(SeanceVectorMemoryORM).where(
                SeanceVectorMemoryORM.seance_id == seance_id
            )
            if source_types:
                stmt = stmt.where(SeanceVectorMemoryORM.source_type.in_(source_types))
            stmt = stmt.order_by(SeanceVectorMemoryORM.id.asc())
            return [self._to_domain(r) for r in session.scalars(stmt).all()]

    def latest_by_source(
        self,
        seance_id: int,
        source_type: str,
    ) -> VectorMemoryItem | None:
        with self._session_factory() as session:
            stmt = (
                select(SeanceVectorMemoryORM)
                .where(
                    SeanceVectorMemoryORM.seance_id == seance_id,
                    SeanceVectorMemoryORM.source_type == source_type,
                )
                .order_by(SeanceVectorMemoryORM.id.desc())
                .limit(1)
            )
            row = session.scalar(stmt)
            return self._to_domain(row) if row is not None else None

    def search_similar(
        self,
        seance_id: int,
        query_embedding: list[float],
        top_k: int = 6,
        source_types: list[str] | None = None,
    ) -> list[VectorMemoryItem]:
        limit = max(1, int(top_k))
        with self._session_factory() as session:
            use_pgvector = bool(getattr(self._session_factory, "pgvector_enabled", False))
            if use_pgvector and session.bind and session.bind.dialect.name == "postgresql":
                stmt = select(SeanceVectorMemoryORM).where(
                    SeanceVectorMemoryORM.seance_id == seance_id
                )
                if source_types:
                    stmt = stmt.where(SeanceVectorMemoryORM.source_type.in_(source_types))
                stmt = stmt.order_by(
                    SeanceVectorMemoryORM.embedding.cosine_distance(query_embedding)
                ).limit(limit)
                return [self._to_domain(r) for r in session.scalars(stmt).all()]

            stmt = select(SeanceVectorMemoryORM).where(
                SeanceVectorMemoryORM.seance_id == seance_id
            )
            if source_types:
                stmt = stmt.where(SeanceVectorMemoryORM.source_type.in_(source_types))
            rows = [self._to_domain(r) for r in session.scalars(stmt).all()]

        scored = sorted(
            rows,
            key=lambda item: _cosine_similarity(query_embedding, item.embedding),
            reverse=True,
        )
        return scored[:limit]
