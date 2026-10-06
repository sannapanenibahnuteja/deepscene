"""Argon2 password verification and narrowly scoped JWT access tokens."""

from datetime import timedelta
from uuid import UUID, uuid4

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

from app.core.config import get_settings
from app.core.database import utcnow

_passwords = PasswordHash.recommended()
# Do the same costly verification for unknown accounts to reduce timing disclosure.
_dummy_hash = _passwords.hash("unused-account-authentication-timing-sentinel")


def hash_password(password: str) -> str:
    return _passwords.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    try:
        valid = _passwords.verify(password, password_hash or _dummy_hash)
        return bool(password_hash) and valid
    except (ValueError, UnknownHashError):
        return False


def create_access_token(user_id: str) -> str:
    settings = get_settings()
    now = utcnow()
    return jwt.encode(
        {
            "sub": user_id,
            "iat": now,
            "nbf": now,
            "exp": now + timedelta(minutes=settings.access_token_expire_minutes),
            "iss": "deepscene",
            "aud": "deepscene-api",
            "jti": str(uuid4()),
            "type": "access",
        },
        settings.secret_key,
        algorithm="HS256",
    )


def decode_access_token(token: str) -> str:
    try:
        claims = jwt.decode(
            token,
            get_settings().secret_key,
            algorithms=["HS256"],
            issuer="deepscene",
            audience="deepscene-api",
            options={"require": ["sub", "exp", "iat", "nbf", "iss", "aud", "jti", "type"]},
        )
        if claims["type"] != "access":
            raise ValueError("Unexpected token type")
        return str(UUID(claims["sub"]))
    except (jwt.InvalidTokenError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("Invalid or expired access token") from exc
