"""SQLAlchemy (PostgreSQL / SQLite) implementation of UserRepository port."""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.domain.entities.user import User, UserRole
from app.domain.errors import UserAlreadyExistsError
from app.infrastructure.persistence.database import UserORM


class SqlUserRepository:
    """Implements UserRepository port using SQLAlchemy sessions (PostgreSQL or SQLite)."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self._session_factory = session_factory

    @staticmethod
    def _to_domain(row: UserORM) -> User:
        return User(
            id=row.id,
            first_name=row.first_name,
            last_name=row.last_name,
            email=row.email,
            password_hash=row.password_hash,
            birthdate=row.birthdate,
            adresse=row.adresse,
            role=UserRole(row.role),
            matricule=row.matricule,
            is_active=row.is_active,
            created_at=row.created_at,
        )

    def get_by_id(self, user_id: int) -> User | None:
        with self._session_factory() as session:
            row = session.get(UserORM, user_id)
            return self._to_domain(row) if row is not None else None

    def get_by_email(self, email: str) -> User | None:
        normalized = email.strip().lower()
        with self._session_factory() as session:
            stmt = select(UserORM).where(UserORM.email == normalized)
            row = session.scalar(stmt)
            return self._to_domain(row) if row is not None else None

    def get_by_matricule(self, matricule: str) -> User | None:
        clean = matricule.strip()
        with self._session_factory() as session:
            stmt = select(UserORM).where(UserORM.matricule == clean)
            row = session.scalar(stmt)
            return self._to_domain(row) if row is not None else None

    def list_all(self) -> list[User]:
        with self._session_factory() as session:
            stmt = select(UserORM).order_by(UserORM.id.asc())
            rows = session.scalars(stmt).all()
            return [self._to_domain(r) for r in rows]

    def create(self, user: User) -> User:
        row = UserORM(
            first_name=user.first_name,
            last_name=user.last_name,
            matricule=user.matricule,
            email=user.email,
            password_hash=user.password_hash,
            birthdate=user.birthdate,
            adresse=user.adresse,
            role=str(user.role),
            is_active=user.is_active,
        )
        with self._session_factory() as session:
            session.add(row)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise UserAlreadyExistsError(
                    "Un compte avec cet email ou ce matricule existe déjà"
                ) from exc
            session.refresh(row)
            return self._to_domain(row)

    def delete(self, user_id: int) -> bool:
        with self._session_factory() as session:
            row = session.get(UserORM, user_id)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True

    def count_by_role(self, role: UserRole) -> int:
        with self._session_factory() as session:
            stmt = select(func.count(UserORM.id)).where(UserORM.role == str(role))
            count = session.scalar(stmt)
            return int(count or 0)


SqliteUserRepository = SqlUserRepository
