"""Classroom domain entity and academic specialty definitions."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from app.domain.errors import ValidationError


class Specialite(StrEnum):
    AI_DATA = "ai_data"
    DEVELOPEMENT = "developement"
    CYBERSECURITY = "cybersecurity"


SPECIALITE_LABELS: dict[Specialite, str] = {
    Specialite.AI_DATA: "AI & Data",
    Specialite.DEVELOPEMENT: "Développement",
    Specialite.CYBERSECURITY: "Cybersécurité",
}


@dataclass
class Classroom:
    """Represents a university class/group with assigned teachers and enrolled students."""

    id: int | None
    year: int
    specialite: Specialite
    group_name: str = "G1"
    student_ids: list[int] = field(default_factory=list)
    teacher_ids: list[int] = field(default_factory=list)
    created_at: datetime | None = None

    @staticmethod
    def _dedupe_ids(raw_ids: list[int] | None) -> list[int]:
        seen: set[int] = set()
        cleaned: list[int] = []
        for item in raw_ids or []:
            int_id = int(item)
            if int_id not in seen:
                seen.add(int_id)
                cleaned.append(int_id)
        return cleaned

    def __post_init__(self) -> None:
        if not isinstance(self.year, int) or not (1 <= self.year <= 5):
            raise ValidationError("L'année doit être comprise entre 1 et 5")

        try:
            self.specialite = Specialite(self.specialite)
        except ValueError as exc:
            raise ValidationError(
                "Spécialité invalide (ai_data, developement ou cybersecurity)"
            ) from exc

        self.group_name = (self.group_name or "").strip() or "G1"
        self.student_ids = self._dedupe_ids(self.student_ids)
        self.teacher_ids = self._dedupe_ids(self.teacher_ids)

    @property
    def label(self) -> str:
        year_str = "1ère année" if self.year == 1 else f"{self.year}ème année"
        spec_label = SPECIALITE_LABELS.get(self.specialite, str(self.specialite))
        return f"{year_str} — {spec_label} ({self.group_name})"
