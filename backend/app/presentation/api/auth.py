"""Authentication and RBAC management API endpoints."""

from datetime import date, datetime

from app.application.use_cases.auth_service import AuthService
from app.config import settings
from app.domain.entities.user import User, UserRole
from app.domain.errors import (
    AuthenticationError,
    UserAlreadyExistsError,
    ValidationError,
)
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

AUTH_COOKIE_NAME = "nimo_session"

router = APIRouter(prefix="/api/auth", tags=["auth"])

_auth_service: AuthService | None = None


def set_auth_service(service: AuthService) -> None:
    global _auth_service
    _auth_service = service


def get_auth_service() -> AuthService:
    if _auth_service is None:
        raise HTTPException(status_code=503, detail="AuthService not initialized")
    return _auth_service


class UserResponse(BaseModel):
    id: int
    first_name: str
    last_name: str
    matricule: str | None = None
    email: str
    birthdate: date
    adresse: str
    role: UserRole
    is_active: bool
    created_at: datetime | None = None


class AuthResponse(BaseModel):
    user: UserResponse
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class AdminCreateUserRequest(BaseModel):
    first_name: str = Field(..., min_length=1)
    last_name: str = Field(..., min_length=1)
    matricule: str | None = None
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=6)
    birthdate: date
    adresse: str = Field(..., min_length=1)
    role: UserRole = UserRole.STUDENT


def _to_user_response(user: User) -> UserResponse:
    assert user.id is not None
    return UserResponse(
        id=user.id,
        first_name=user.first_name,
        last_name=user.last_name,
        matricule=user.matricule,
        email=user.email,
        birthdate=user.birthdate,
        adresse=user.adresse,
        role=user.role,
        is_active=user.is_active,
        created_at=user.created_at,
    )


def _extract_token(request: Request) -> str | None:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    return None


def get_current_user(request: Request) -> User:
    """FastAPI dependency enforcing valid authentication via Bearer header or HttpOnly cookie."""
    service = get_auth_service()
    token = _extract_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentification requise")
    try:
        return service.authenticate_token(token)
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def require_roles(*allowed_roles: UserRole):
    """FastAPI dependency factory enforcing role-based authorization."""

    def _checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail="Vous n'avez pas les droits nécessaires pour cette action",
            )
        return user

    return _checker


def _set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        path="/",
        max_age=max(3600, settings.AUTH_TOKEN_EXPIRE_HOURS * 3600),
    )


@router.post("/login", response_model=AuthResponse)
async def login(body: LoginRequest, response: Response):
    """Authenticate by email or matricule and password."""
    service = get_auth_service()
    try:
        user, token = service.login(body.identifier, body.password)
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    _set_auth_cookie(response, token)
    return AuthResponse(user=_to_user_response(user), access_token=token)


@router.post("/logout")
async def logout(response: Response):
    """Clear the HttpOnly session cookie."""
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@router.get("/me", response_model=UserResponse)
async def get_me(user: User = Depends(get_current_user)):
    """Return the currently authenticated user profile."""
    return _to_user_response(user)


@router.get("/users", response_model=list[UserResponse])
async def list_users(_admin: User = Depends(require_roles(UserRole.ADMINISTRATOR))):
    """List all registered users (administrator only)."""
    service = get_auth_service()
    return [_to_user_response(u) for u in service.list_users()]


@router.post("/users", response_model=UserResponse, status_code=201)
async def create_user_as_admin(
    body: AdminCreateUserRequest,
    _admin: User = Depends(require_roles(UserRole.ADMINISTRATOR)),
):
    """Create any user role including administrator (administrator only)."""
    service = get_auth_service()
    try:
        user = service.create_user_as_admin(
            first_name=body.first_name,
            last_name=body.last_name,
            email=body.email,
            password=body.password,
            birthdate=body.birthdate,
            adresse=body.adresse,
            role=body.role,
            matricule=body.matricule,
        )
    except UserAlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_user_response(user)


@router.delete("/users/{user_id}")
async def delete_user(
    user_id: int,
    admin: User = Depends(require_roles(UserRole.ADMINISTRATOR)),
):
    """Delete a user by ID (administrator only)."""
    assert admin.id is not None
    service = get_auth_service()
    try:
        deleted = service.delete_user(user_id=user_id, acting_user_id=admin.id)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not deleted:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable")
    return {"status": "deleted", "id": user_id}
