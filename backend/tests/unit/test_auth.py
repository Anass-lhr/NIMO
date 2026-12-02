"""Unit tests for authentication domain entities, security adapters, and AuthService."""

from datetime import date, datetime

import pytest
from app.application.use_cases.auth_service import AuthService
from app.domain.entities.user import User, UserRole
from app.domain.errors import (
    AuthenticationError,
    AuthorizationError,
    UserAlreadyExistsError,
    ValidationError,
)
from app.infrastructure.auth.security import Hs256TokenService, ScryptPasswordHasher
from app.infrastructure.persistence.database import create_session_factory
from app.infrastructure.persistence.user_repository import SqliteUserRepository


def test_scrypt_password_hasher():
    hasher = ScryptPasswordHasher()
    hashed = hasher.hash("Secret123")
    assert hashed.startswith("scrypt$")
    assert hasher.verify("Secret123", hashed) is True
    assert hasher.verify("WrongPass", hashed) is False
    assert hasher.verify("Secret123", "malformed") is False


def test_hs256_token_service_create_decode_and_tamper():
    service = Hs256TokenService(secret_key="unit-test-secret", expire_hours=1)
    user = User(
        id=42,
        first_name="Salma",
        last_name="Benali",
        email="salma@ecole.ma",
        password_hash="scrypt$00$00",
        birthdate=date(2002, 5, 14),
        adresse="Casablanca",
        role=UserRole.STUDENT,
        matricule="ETU-42",
        created_at=datetime.now(),
    )

    token = service.create_access_token(user)
    payload = service.decode_access_token(token)
    assert payload["sub"] == "42"
    assert payload["role"] == "student"

    # Tampered signature rejected
    parts = token.split(".")
    tampered = f"{parts[0]}.{parts[1]}.tampered_sig"
    with pytest.raises(AuthenticationError):
        service.decode_access_token(tampered)

    # Expired token rejected
    expired_service = Hs256TokenService(secret_key="unit-test-secret", expire_hours=1)
    expired_service._expire_seconds = -10
    expired_token = expired_service.create_access_token(user)
    with pytest.raises(AuthenticationError):
        service.decode_access_token(expired_token)


def test_user_entity_validation_requires_matricule_for_student_and_teacher():
    with pytest.raises(ValidationError):
        User(
            id=None,
            first_name="Ali",
            last_name="Tazi",
            email="ali@ecole.ma",
            password_hash="hash",
            birthdate=date(2001, 1, 10),
            adresse="Rabat",
            role=UserRole.STUDENT,
            matricule=None,
        )

    with pytest.raises(ValidationError):
        User(
            id=None,
            first_name="Nadia",
            last_name="Idrissi",
            email="nadia@ecole.ma",
            password_hash="hash",
            birthdate=date(1985, 3, 20),
            adresse="Rabat",
            role=UserRole.TEACHER,
            matricule="   ",
        )

    admin = User(
        id=1,
        first_name="Admin",
        last_name="Root",
        email=" ADMIN@NIMO.EDU ",
        password_hash="hash",
        birthdate=date(1990, 1, 1),
        adresse="Administration",
        role=UserRole.ADMINISTRATOR,
        matricule=None,
    )
    assert admin.email == "admin@nimo.edu"
    assert admin.matricule is None


def test_auth_service_full_lifecycle(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'auth_unit.db').as_posix()}"
    session_factory = create_session_factory(db_url)
    repo = SqliteUserRepository(session_factory)
    hasher = ScryptPasswordHasher()
    tokens = Hs256TokenService(secret_key="unit-secret", expire_hours=24)
    auth = AuthService(user_repo=repo, password_hasher=hasher, token_service=tokens)

    # Seed default admin idempotently
    seeded = auth.ensure_default_admin(
        first_name="Admin",
        last_name="NIMO",
        email="admin@nimo.edu",
        password="AdminPassword1",
        birthdate=date(1990, 1, 1),
        adresse="Campus",
    )
    assert seeded is not None and seeded.role == UserRole.ADMINISTRATOR
    assert (
        auth.ensure_default_admin(
            first_name="Admin",
            last_name="NIMO",
            email="admin@nimo.edu",
            password="AdminPassword1",
            birthdate=date(1990, 1, 1),
            adresse="Campus",
        )
        is None
    )

    # Self-register admin blocked
    with pytest.raises(AuthorizationError):
        auth.register(
            first_name="Hacker",
            last_name="User",
            email="hacker@ecole.ma",
            password="password123",
            birthdate=date(2000, 1, 1),
            adresse="Rue 1",
            role=UserRole.ADMINISTRATOR,
            allow_admin=False,
        )

    # Register student and teacher
    student, stu_token = auth.register(
        first_name="Yassine",
        last_name="Amrani",
        email="yassine@ecole.ma",
        password="password123",
        birthdate=date(2003, 7, 15),
        adresse="Fès",
        role=UserRole.STUDENT,
        matricule="ETU-2026-01",
    )
    assert student.id is not None
    assert auth.authenticate_token(stu_token).email == "yassine@ecole.ma"

    # Duplicate email or matricule rejected
    with pytest.raises(UserAlreadyExistsError):
        auth.register(
            first_name="Other",
            last_name="Student",
            email="YASSINE@ecole.ma",
            password="password123",
            birthdate=date(2003, 1, 1),
            adresse="Fès",
            role=UserRole.STUDENT,
            matricule="ETU-999",
        )
    with pytest.raises(UserAlreadyExistsError):
        auth.register(
            first_name="Other",
            last_name="Teacher",
            email="other@ecole.ma",
            password="password123",
            birthdate=date(1980, 1, 1),
            adresse="Fès",
            role=UserRole.TEACHER,
            matricule="ETU-2026-01",
        )

    # Login via email and via matricule
    u_by_email, _ = auth.login("yassine@ecole.ma", "password123")
    u_by_mat, _ = auth.login("ETU-2026-01", "password123")
    assert u_by_email.id == student.id == u_by_mat.id

    with pytest.raises(AuthenticationError):
        auth.login("ETU-2026-01", "wrongpass")

    # Admin creates another admin and deletes student; cannot delete self
    second_admin = auth.create_user_as_admin(
        first_name="Directeur",
        last_name="Etudes",
        email="dir@nimo.edu",
        password="password123",
        birthdate=date(1975, 4, 2),
        adresse="Administration",
        role=UserRole.ADMINISTRATOR,
    )
    assert second_admin.role == UserRole.ADMINISTRATOR
    assert len(auth.list_users()) == 3

    with pytest.raises(ValidationError):
        auth.delete_user(user_id=seeded.id, acting_user_id=seeded.id)

    assert auth.delete_user(user_id=student.id, acting_user_id=seeded.id) is True
    assert len(auth.list_users()) == 2
