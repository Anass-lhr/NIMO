"""Authentication and user management application service."""

from datetime import date, datetime

from app.domain.entities.user import User, UserRole
from app.domain.errors import (
    AuthenticationError,
    AuthorizationError,
    UserAlreadyExistsError,
    ValidationError,
)
from app.domain.ports.auth import PasswordHasher, TokenService, UserRepository


class AuthService:
    """Orchestrates registration, login, token verification, and admin user management."""

    def __init__(
        self,
        user_repo: UserRepository,
        password_hasher: PasswordHasher,
        token_service: TokenService,
    ):
        self._user_repo = user_repo
        self._password_hasher = password_hasher
        self._token_service = token_service

    def register(
        self,
        *,
        first_name: str,
        last_name: str,
        email: str,
        password: str,
        birthdate: date,
        adresse: str,
        role: UserRole,
        matricule: str | None = None,
        allow_admin: bool = False,
    ) -> tuple[User, str]:
        role = UserRole(role)
        if role == UserRole.ADMINISTRATOR and not allow_admin:
            raise AuthorizationError(
                "La création d'un compte administrateur est réservée à l'administration"
            )

        normalized_email = email.strip().lower()
        if not normalized_email or "@" not in normalized_email:
            raise ValidationError("Une adresse email valide est obligatoire")
        if len(password) < 6:
            raise ValidationError("Le mot de passe doit contenir au moins 6 caractères")

        if self._user_repo.get_by_email(normalized_email) is not None:
            raise UserAlreadyExistsError("Cet email est déjà utilisé")

        clean_matricule = matricule.strip() if matricule and matricule.strip() else None
        if clean_matricule is not None and self._user_repo.get_by_matricule(clean_matricule) is not None:
            raise UserAlreadyExistsError("Ce matricule est déjà utilisé")

        password_hash = self._password_hasher.hash(password)
        user = User(
            id=None,
            first_name=first_name,
            last_name=last_name,
            email=normalized_email,
            password_hash=password_hash,
            birthdate=birthdate,
            adresse=adresse,
            role=role,
            matricule=clean_matricule,
            is_active=True,
            created_at=datetime.now(),
        )
        created = self._user_repo.create(user)
        token = self._token_service.create_access_token(created)
        return created, token

    def login(self, identifier: str, password: str) -> tuple[User, str]:
        ident = identifier.strip()
        if not ident or not password:
            raise AuthenticationError("Identifiants invalides")

        user: User | None = None
        if "@" in ident:
            user = self._user_repo.get_by_email(ident.lower())
        else:
            user = self._user_repo.get_by_matricule(ident)
            if user is None:
                user = self._user_repo.get_by_email(ident.lower())

        if (
            user is None
            or not user.is_active
            or not self._password_hasher.verify(password, user.password_hash)
        ):
            raise AuthenticationError("Identifiants invalides")

        token = self._token_service.create_access_token(user)
        return user, token

    def authenticate_token(self, token: str) -> User:
        payload = self._token_service.decode_access_token(token)
        sub = payload.get("sub")
        if sub is None:
            raise AuthenticationError("Jeton invalide")
        try:
            user_id = int(sub)
        except (TypeError, ValueError) as exc:
            raise AuthenticationError("Jeton invalide") from exc

        user = self._user_repo.get_by_id(user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Session invalide ou compte désactivé")
        return user

    def ensure_default_admin(
        self,
        *,
        first_name: str,
        last_name: str,
        email: str,
        password: str,
        birthdate: date,
        adresse: str,
    ) -> User | None:
        if self._user_repo.count_by_role(UserRole.ADMINISTRATOR) > 0:
            return None
        user, _ = self.register(
            first_name=first_name,
            last_name=last_name,
            email=email,
            password=password,
            birthdate=birthdate,
            adresse=adresse,
            role=UserRole.ADMINISTRATOR,
            matricule=None,
            allow_admin=True,
        )
        return user

    def list_users(self) -> list[User]:
        return self._user_repo.list_all()

    def create_user_as_admin(
        self,
        *,
        first_name: str,
        last_name: str,
        email: str,
        password: str,
        birthdate: date,
        adresse: str,
        role: UserRole,
        matricule: str | None = None,
    ) -> User:
        user, _ = self.register(
            first_name=first_name,
            last_name=last_name,
            email=email,
            password=password,
            birthdate=birthdate,
            adresse=adresse,
            role=role,
            matricule=matricule,
            allow_admin=True,
        )
        return user

    def delete_user(self, user_id: int, acting_user_id: int) -> bool:
        if user_id == acting_user_id:
            raise ValidationError("Vous ne pouvez pas supprimer votre propre compte")
        return self._user_repo.delete(user_id)
