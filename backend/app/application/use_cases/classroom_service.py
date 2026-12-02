"""Classroom management use cases (Admin CRUD, teacher & student assignment)."""

from datetime import datetime

from app.domain.entities.classroom import Classroom, Specialite
from app.domain.entities.user import UserRole
from app.domain.errors import ValidationError
from app.domain.ports.auth import UserRepository
from app.domain.ports.classroom import ClassroomRepository


class ClassroomService:
    """Application service managing academic classes/groups, assigned teachers, and students."""

    def __init__(self, classroom_repo: ClassroomRepository, user_repo: UserRepository):
        self._classroom_repo = classroom_repo
        self._user_repo = user_repo

    def _validate_role_ids(
        self,
        user_ids: list[int],
        expected_role: UserRole,
        role_label: str,
    ) -> list[int]:
        validated: list[int] = []
        seen: set[int] = set()
        for raw_id in user_ids:
            uid = int(raw_id)
            if uid in seen:
                continue
            seen.add(uid)
            user = self._user_repo.get_by_id(uid)
            if user is None:
                raise ValidationError(f"Utilisateur introuvable (id={uid})")
            if user.role != expected_role:
                raise ValidationError(
                    f"L'utilisateur {user.first_name} {user.last_name} (id={uid}) n'est pas un {role_label}"
                )
            validated.append(uid)
        return validated

    def create_class(
        self,
        *,
        year: int,
        specialite: Specialite,
        group_name: str = "G1",
        student_ids: list[int] | None = None,
        teacher_ids: list[int] | None = None,
    ) -> Classroom:
        clean_students = self._validate_role_ids(
            student_ids or [], UserRole.STUDENT, "étudiant"
        )
        clean_teachers = self._validate_role_ids(
            teacher_ids or [], UserRole.TEACHER, "enseignant"
        )
        classroom = Classroom(
            id=None,
            year=year,
            specialite=specialite,
            group_name=group_name,
            student_ids=clean_students,
            teacher_ids=clean_teachers,
            created_at=datetime.now(),
        )
        return self._classroom_repo.create(classroom)

    def list_classes(self) -> list[Classroom]:
        return self._classroom_repo.list_all()

    def list_classes_for_student(self, student_id: int) -> list[Classroom]:
        return self._classroom_repo.list_for_student(student_id)

    def list_classes_for_teacher(self, teacher_id: int) -> list[Classroom]:
        return self._classroom_repo.list_for_teacher(teacher_id)

    def update_class_students(self, class_id: int, student_ids: list[int]) -> Classroom | None:
        clean_students = self._validate_role_ids(
            student_ids, UserRole.STUDENT, "étudiant"
        )
        return self._classroom_repo.update_students(class_id, clean_students)

    def update_class_teachers(self, class_id: int, teacher_ids: list[int]) -> Classroom | None:
        clean_teachers = self._validate_role_ids(
            teacher_ids, UserRole.TEACHER, "enseignant"
        )
        return self._classroom_repo.update_teachers(class_id, clean_teachers)

    def delete_class(self, class_id: int) -> bool:
        return self._classroom_repo.delete(class_id)
