"""Class management endpoints (Admin CRUD & teacher/student assignment, scoped read views)."""

from datetime import datetime

from app.application.use_cases.classroom_service import ClassroomService
from app.domain.entities.classroom import Classroom, Specialite
from app.domain.entities.user import User, UserRole
from app.domain.errors import ValidationError
from app.presentation.api.auth import get_current_user, require_roles
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/classes", tags=["classes"])

_classroom_service: ClassroomService | None = None


def set_classroom_service(service: ClassroomService) -> None:
    global _classroom_service
    _classroom_service = service


def get_classroom_service() -> ClassroomService:
    if _classroom_service is None:
        raise HTTPException(status_code=503, detail="ClassroomService not initialized")
    return _classroom_service


class ClassResponse(BaseModel):
    id: int
    year: int
    specialite: Specialite
    group_name: str
    label: str
    student_ids: list[int]
    teacher_ids: list[int]
    created_at: datetime | None = None


class CreateClassRequest(BaseModel):
    year: int = Field(..., ge=1, le=5)
    specialite: Specialite
    group_name: str = Field(default="G1", min_length=1, max_length=32)
    student_ids: list[int] = Field(default_factory=list)
    teacher_ids: list[int] = Field(default_factory=list)


class UpdateClassStudentsRequest(BaseModel):
    student_ids: list[int] = Field(default_factory=list)


class UpdateClassTeachersRequest(BaseModel):
    teacher_ids: list[int] = Field(default_factory=list)


def _to_class_response(cls: Classroom) -> ClassResponse:
    assert cls.id is not None
    return ClassResponse(
        id=cls.id,
        year=cls.year,
        specialite=cls.specialite,
        group_name=cls.group_name,
        label=cls.label,
        student_ids=list(cls.student_ids),
        teacher_ids=list(cls.teacher_ids),
        created_at=cls.created_at,
    )


@router.get("", response_model=list[ClassResponse])
async def list_classes(user: User = Depends(get_current_user)):
    """List classes: all for admin, assigned for teacher, enrolled for student."""
    service = get_classroom_service()
    if user.role == UserRole.ADMINISTRATOR:
        classes = service.list_classes()
    elif user.role == UserRole.TEACHER:
        assert user.id is not None
        classes = service.list_classes_for_teacher(user.id)
    else:
        assert user.id is not None
        classes = service.list_classes_for_student(user.id)
    return [_to_class_response(c) for c in classes]


@router.post("", response_model=ClassResponse, status_code=201)
async def create_class(
    body: CreateClassRequest,
    _admin: User = Depends(require_roles(UserRole.ADMINISTRATOR)),
):
    """Create a class with year (1-5), specialite, group, teachers, and students (admin only)."""
    service = get_classroom_service()
    try:
        cls = service.create_class(
            year=body.year,
            specialite=body.specialite,
            group_name=body.group_name,
            student_ids=body.student_ids,
            teacher_ids=body.teacher_ids,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_class_response(cls)


@router.put("/{class_id}/students", response_model=ClassResponse)
async def update_class_students(
    class_id: int,
    body: UpdateClassStudentsRequest,
    _admin: User = Depends(require_roles(UserRole.ADMINISTRATOR)),
):
    """Update the list of student IDs enrolled in a class (admin only)."""
    service = get_classroom_service()
    try:
        updated = service.update_class_students(class_id, body.student_ids)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Classe introuvable")
    return _to_class_response(updated)


@router.put("/{class_id}/teachers", response_model=ClassResponse)
async def update_class_teachers(
    class_id: int,
    body: UpdateClassTeachersRequest,
    _admin: User = Depends(require_roles(UserRole.ADMINISTRATOR)),
):
    """Assign teachers to a class (admin only)."""
    service = get_classroom_service()
    try:
        updated = service.update_class_teachers(class_id, body.teacher_ids)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Classe introuvable")
    return _to_class_response(updated)


@router.delete("/{class_id}")
async def delete_class(
    class_id: int,
    _admin: User = Depends(require_roles(UserRole.ADMINISTRATOR)),
):
    """Delete a class by ID (admin only)."""
    service = get_classroom_service()
    if not service.delete_class(class_id):
        raise HTTPException(status_code=404, detail="Classe introuvable")
    return {"status": "deleted", "id": class_id}
