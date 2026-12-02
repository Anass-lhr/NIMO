"""Password hashing (scrypt) and HS256 JWT token adapters using Python stdlib."""

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from app.domain.entities.user import User
from app.domain.errors import AuthenticationError


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


class ScryptPasswordHasher:
    """PasswordHasher implementation backed by hashlib.scrypt."""

    def hash(self, password: str) -> str:
        salt = secrets.token_bytes(16)
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=2**14,
            r=8,
            p=1,
            dklen=32,
        )
        return f"scrypt${salt.hex()}${dk.hex()}"

    def verify(self, password: str, password_hash: str) -> bool:
        try:
            scheme, salt_hex, expected_hex = password_hash.split("$", 2)
            if scheme != "scrypt":
                return False
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(expected_hex)
        except (ValueError, TypeError):
            return False

        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=2**14,
            r=8,
            p=1,
            dklen=len(expected),
        )
        return hmac.compare_digest(dk, expected)


class Hs256TokenService:
    """TokenService implementation generating and validating HS256 JWT tokens."""

    def __init__(self, secret_key: str, expire_hours: int = 24):
        self._secret_bytes = secret_key.encode("utf-8")
        self._expire_seconds = max(60, int(expire_hours) * 3600)

    def create_access_token(self, user: User) -> str:
        if user.id is None:
            raise ValueError("Cannot create token for unsaved user without id")

        now = int(time.time())
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": str(user.id),
            "email": user.email,
            "role": str(user.role),
            "iat": now,
            "exp": now + self._expire_seconds,
        }
        header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        signature = hmac.new(self._secret_bytes, signing_input, hashlib.sha256).digest()
        return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"

    def decode_access_token(self, token: str) -> dict[str, Any]:
        if not token or not isinstance(token, str):
            raise AuthenticationError("Jeton manquant")

        parts = token.strip().split(".")
        if len(parts) != 3:
            raise AuthenticationError("Format de jeton invalide")

        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(self._secret_bytes, signing_input, hashlib.sha256).digest()

        try:
            provided_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise AuthenticationError("Signature de jeton invalide") from exc

        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthenticationError("Signature de jeton invalide")

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("Contenu de jeton illisible") from exc

        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or exp <= time.time():
            raise AuthenticationError("Session expirée, veuillez vous reconnecter")

        return payload
