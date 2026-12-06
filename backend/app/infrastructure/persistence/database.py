"""SQLAlchemy database configuration and ORM models (PostgreSQL + pgvector & SQLite)."""

import logging
import re
from datetime import date, datetime
from pathlib import Path

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    text,
)
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.types import TypeDecorator

logger = logging.getLogger(__name__)

_PGVECTOR_AVAILABLE = False


class FlexibleVector(TypeDecorator):
    """Stores embeddings as native pgvector `vector(dim)` when available on PostgreSQL, or JSON."""

    impl = JSON
    cache_ok = False
    comparator_factory = Vector.comparator_factory

    def __init__(self, dim: int = 768):
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and _PGVECTOR_AVAILABLE:
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON())


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class UserORM(Base):
    """SQLAlchemy ORM model for NIMO users (student, teacher, administrator)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    first_name: Mapped[str] = mapped_column(String(100), nullable=False)
    last_name: Mapped[str] = mapped_column(String(100), nullable=False)
    matricule: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True, index=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    birthdate: Mapped[date] = mapped_column(Date, nullable=False)
    adresse: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.now)


class ClassroomORM(Base):
    """SQLAlchemy ORM model for academic classes/groups with enrolled student IDs."""

    __tablename__ = "classes"
    __table_args__ = (
        UniqueConstraint("year", "specialite", "group_name", name="uq_class_year_spec_group"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    specialite: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    group_name: Mapped[str] = mapped_column(String(32), nullable=False, default="G1")
    student_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False, default=list)
    teacher_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.now)


class SeanceORM(Base):
    """SQLAlchemy ORM model for teaching session metadata & generated artifacts."""

    __tablename__ = "seances"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    class_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("classes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    teacher_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    summary_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_pdf_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    video_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    published_to_students: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.now)


class SeanceVectorMemoryORM(Base):
    """Vector database table storing embedded board extractions and agent interactions."""

    __tablename__ = "seance_vector_memory"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    seance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("seances.id", ondelete="CASCADE"), nullable=False, index=True
    )
    class_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("classes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    agent_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    embedding: Mapped[list[float]] = mapped_column(FlexibleVector(768), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.now)


def _ensure_postgres_database_exists(database_url: str) -> None:
    """Create the target PostgreSQL database automatically if it does not exist yet."""
    url = make_url(database_url)
    db_name = url.database
    if not db_name or db_name == "postgres":
        return

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", db_name):
        raise ValueError(f"Invalid PostgreSQL database name: {db_name!r}")

    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT", pool_pre_ping=True)
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": db_name},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    finally:
        admin_engine.dispose()


def create_session_factory(database_url: str) -> sessionmaker[Session]:
    """Create SQLAlchemy engine, enable pgvector if present, initialize schema, and return sessionmaker."""
    global _PGVECTOR_AVAILABLE

    normalized_url = database_url
    if normalized_url.startswith("postgresql://"):
        normalized_url = "postgresql+psycopg://" + normalized_url[len("postgresql://") :]

    engine_kwargs: dict = {}
    is_postgres = False
    if normalized_url.startswith("sqlite:///"):
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        db_part = normalized_url[len("sqlite:///") :]
        if db_part == ":memory:":
            engine_kwargs["poolclass"] = StaticPool
        else:
            Path(db_part).parent.mkdir(parents=True, exist_ok=True)
    elif normalized_url == "sqlite://":
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        engine_kwargs["poolclass"] = StaticPool
    elif normalized_url.startswith("postgresql"):
        is_postgres = True
        _ensure_postgres_database_exists(normalized_url)
        engine_kwargs["pool_pre_ping"] = True

    engine = create_engine(normalized_url, **engine_kwargs)

    pgvector_enabled = False
    if is_postgres:
        with engine.begin() as conn:
            has_vector = conn.execute(
                text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
            ).scalar()
            if has_vector:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                pgvector_enabled = True
                logger.info("Native pgvector extension enabled on PostgreSQL.")
            else:
                logger.warning(
                    "pgvector extension not installed on PostgreSQL server; "
                    "using JSON vector column fallback in seance_vector_memory."
                )

            # Remove obsolete plain-text board/message storage and add teacher_ids to existing classes
            conn.execute(text("DROP TABLE IF EXISTS seance_messages"))
            conn.execute(text("ALTER TABLE IF EXISTS seances DROP COLUMN IF EXISTS board_transcript"))
            conn.execute(
                text(
                    "ALTER TABLE IF EXISTS classes ADD COLUMN IF NOT EXISTS "
                    "teacher_ids JSON NOT NULL DEFAULT '[]'::json"
                )
            )
            conn.execute(
                text(
                    "ALTER TABLE IF EXISTS seance_vector_memory ADD COLUMN IF NOT EXISTS "
                    "metadata_json JSON NOT NULL DEFAULT '{}'::json"
                )
            )

        _PGVECTOR_AVAILABLE = pgvector_enabled

    Base.metadata.create_all(engine)

    if is_postgres and pgvector_enabled:
        with engine.begin() as conn:
            emb_type = conn.execute(
                text(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_name = 'seance_vector_memory' AND column_name = 'embedding'"
                )
            ).scalar()
            if emb_type in ("json", "jsonb"):
                conn.execute(
                    text(
                        "ALTER TABLE seance_vector_memory "
                        "ALTER COLUMN embedding TYPE vector(768) "
                        "USING (embedding::text)::vector"
                    )
                )
                logger.info("Converted existing JSON embeddings to native pgvector vector(768).")
                emb_type = "USER-DEFINED"
            if emb_type == "USER-DEFINED":
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_seance_vector_memory_embedding_hnsw "
                        "ON seance_vector_memory USING hnsw (embedding vector_cosine_ops)"
                    )
                )

    sf = sessionmaker(bind=engine, expire_on_commit=False)
    sf.pgvector_enabled = pgvector_enabled  # type: ignore[attr-defined]
    return sf
