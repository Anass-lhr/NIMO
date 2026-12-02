"""User domain entity and role definitions."""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from app.domain.errors import ValidationError


class UserRole(StrEnum):
    STUDENT = "student"
    TEACHER = "teacher"
    ADMINISTRATOR = "administrator"


@dataclass
class User:
    """Domain entity representing an authenticated NIMO user."""

    id: int | None
    first_name: str
    last_name: str
    email: str
    password_hash: str
    birthdate: date
    adresse: str
    role: UserRole
    matricule: str | None = None
    is_active: bool = True
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        self.first_name = self.first_name.strip()
        self.last_name = self.last_name.strip()
        self.email = self.email.strip().lower()
        self.adresse = self.adresse.strip()
        self.role = UserRole(self.role)
        self.matricule = self.matricule.strip() if self.matricule and self.matricule.strip() else None

        if not self.first_name:
            raise ValidationError("Le prénom est obligatoire")
        if not self.last_name:
            raise ValidationError("Le nom est obligatoire")
        if not self.email or "@" not in self.email:
            raise ValidationError("Une adresse email valide est obligatoire")
        if not self.adresse:
            raise ValidationError("L'adresse est obligatoire")
        if self.role in (UserRole.STUDENT, UserRole.TEACHER) and not self.matricule:
            raise ValidationError("Le matricule est obligatoire pour un étudiant ou un enseignant")
