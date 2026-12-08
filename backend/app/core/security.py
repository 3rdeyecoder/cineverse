"""Password hashing and tokens.

* Passwords: Argon2id (memory-hard, OWASP-recommended).  Only the hash is stored.
* Access tokens: short-lived JWTs (default 15 min) sent as `Authorization: Bearer`.
  Kept in memory by the frontend, never in localStorage.
* Refresh tokens: 256-bit random strings in an HttpOnly, SameSite=Lax cookie scoped to
  /api/v1/auth.  Only their SHA-256 is stored, so a database leak does not leak sessions.
  Each refresh rotates the token; reuse of a revoked token revokes the whole family.
"""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from app.core.config import get_settings

_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    return _hasher.check_needs_rehash(password_hash)


def create_access_token(user_id: int) -> tuple[str, int]:
    s = get_settings()
    exp = datetime.now(timezone.utc) + timedelta(minutes=s.access_token_minutes)
    token = jwt.encode({"sub": str(user_id), "exp": exp, "type": "access", "iat": datetime.now(timezone.utc)},
                       s.jwt_secret, algorithm=s.jwt_algorithm)
    return token, s.access_token_minutes * 60


def decode_access_token(token: str) -> int | None:
    s = get_settings()
    try:
        payload = jwt.decode(token, s.jwt_secret, algorithms=[s.jwt_algorithm])
    except jwt.PyJWTError:
        return None
    if payload.get("type") != "access":
        return None
    try:
        return int(payload["sub"])
    except (KeyError, ValueError):
        return None


def new_opaque_token() -> tuple[str, str]:
    """Returns (token for the client, sha256 hex to store)."""
    token = secrets.token_urlsafe(32)
    return token, sha256(token)


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
