from __future__ import annotations

import logging
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select, update

from app.api.deps import DB, CurrentUser
from app.core.config import get_settings
from app.core.observability import rate_limit
from app.core.security import (create_access_token, hash_password, needs_rehash, new_opaque_token, sha256,
                               verify_password)
from app.db.models import PasswordResetToken, User, UserPreference, UserProfileRow, UserSession, Watchlist
from app.schemas.api import (ChangePasswordIn, LoginIn, RegisterIn, ResetConfirmIn, ResetRequestIn, TokenOut)
from app.api.v1.users import me_payload

router = APIRouter(prefix="/auth", tags=["auth"])
log = logging.getLogger("cineverse.auth")
REFRESH_COOKIE = "cv_refresh"
# A browser can lose a refresh response (navigation aborts the request after the server rotated
# the token).  A token rotated within this window may be presented once more without being
# treated as theft; anything older, or revoked by logout/reset, revokes the whole family.
ROTATION_GRACE = timedelta(seconds=30)
_DUMMY_HASH = hash_password("timing-equaliser-not-a-real-password")


def _set_refresh(response: Response, token: str) -> None:
    s = get_settings()
    response.set_cookie(REFRESH_COOKIE, token, max_age=s.refresh_token_days * 86400, httponly=True,
                        secure=s.cookie_secure, samesite="lax", path="/api/v1/auth", domain=s.cookie_domain)


def _issue(db, user: User, response: Response, request: Request, family: str | None = None) -> TokenOut:
    s = get_settings()
    raw, digest = new_opaque_token()
    db.add(UserSession(user_id=user.id, token_hash=digest, family=family or secrets.token_hex(8),
                       expires_at=datetime.now(timezone.utc) + timedelta(days=s.refresh_token_days),
                       user_agent=(request.headers.get("user-agent") or "")[:255]))
    db.commit()
    _set_refresh(response, raw)
    access, ttl = create_access_token(user.id)
    return TokenOut(access_token=access, expires_in=ttl, user=me_payload(db, user))


def _get_by_email(db, email: str) -> User | None:
    return db.scalar(select(User).where(func.lower(User.email) == email.lower()))


@router.post("/register", response_model=TokenOut, status_code=201, dependencies=[Depends(rate_limit("auth"))])
def register(body: RegisterIn, db: DB, response: Response, request: Request):
    if _get_by_email(db, body.email):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(email=body.email.lower(), password_hash=hash_password(body.password))
    db.add(user)
    db.flush()
    db.add(UserProfileRow(user_id=user.id, display_name=body.display_name, avatar_hue=secrets.randbelow(360)))
    db.add(UserPreference(user_id=user.id, favorite_genres=[]))
    db.add(Watchlist(user_id=user.id, name="My Watchlist", is_default=True))
    db.commit()
    db.refresh(user)
    return _issue(db, user, response, request)


@router.post("/login", response_model=TokenOut, dependencies=[Depends(rate_limit("auth"))])
def login(body: LoginIn, db: DB, response: Response, request: Request):
    user = _get_by_email(db, body.email)
    # same error and similar timing whether the email exists or not
    if user is None:
        verify_password(body.password, _DUMMY_HASH)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    if not verify_password(body.password, user.password_hash) or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)
    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    return _issue(db, user, response, request)


@router.post("/refresh", response_model=TokenOut, dependencies=[Depends(rate_limit("refresh"))])
def refresh(db: DB, response: Response, request: Request, cv_refresh: str | None = Cookie(None)):
    if not cv_refresh:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "No session")
    sess = db.scalar(select(UserSession).where(UserSession.token_hash == sha256(cv_refresh)))
    now = datetime.now(timezone.utc)
    if sess is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired")
    in_grace = sess.rotated_at is not None and now - sess.rotated_at < ROTATION_GRACE and sess.revoked_at == sess.rotated_at
    if sess.revoked_at is not None and not in_grace:
        # a rotated token was replayed: treat as theft and end every session in that family
        db.execute(update(UserSession).where(UserSession.family == sess.family, UserSession.revoked_at.is_(None))
                   .values(revoked_at=now))
        db.commit()
        log.warning("refresh token reuse detected", extra={"user_id": sess.user_id})
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired")
    if sess.expires_at < now:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired")
    user = db.get(User, sess.user_id)
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired")
    if sess.revoked_at is None:
        sess.revoked_at = sess.rotated_at = now
    db.commit()
    return _issue(db, user, response, request, family=sess.family)


@router.post("/logout", status_code=204)
def logout(db: DB, response: Response, cv_refresh: str | None = Cookie(None)):
    if cv_refresh:
        db.execute(update(UserSession).where(UserSession.token_hash == sha256(cv_refresh))
                   .values(revoked_at=datetime.now(timezone.utc)))
        db.commit()
    s = get_settings()
    response.delete_cookie(REFRESH_COOKIE, path="/api/v1/auth", domain=s.cookie_domain)
    response.status_code = 204
    return response


@router.post("/password-reset/request", status_code=202, dependencies=[Depends(rate_limit("auth"))])
def request_reset(body: ResetRequestIn, db: DB):
    """Always 202, so the endpoint cannot be used to discover which emails have accounts.
    Email delivery is not configured in this release: outside production the reset link is
    logged and returned as `dev_reset_url` so the flow can be exercised locally."""
    s = get_settings()
    user = _get_by_email(db, body.email)
    out: dict = {"message": "If an account exists for that email, a reset link has been sent."}
    if user:
        raw, digest = new_opaque_token()
        db.add(PasswordResetToken(user_id=user.id, token_hash=digest,
                                  expires_at=datetime.now(timezone.utc) + timedelta(minutes=s.password_reset_minutes)))
        db.commit()
        url = f"{s.frontend_url}/reset-password?token={raw}"
        if not s.is_production:
            log.info(f"password reset link (dev only): {url}")
            out["dev_reset_url"] = url
    return out


@router.post("/password-reset/confirm", status_code=204, dependencies=[Depends(rate_limit("auth"))])
def confirm_reset(body: ResetConfirmIn, db: DB):
    now = datetime.now(timezone.utc)
    tok = db.scalar(select(PasswordResetToken).where(PasswordResetToken.token_hash == sha256(body.token)))
    if tok is None or tok.used_at is not None or tok.expires_at < now:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This reset link is invalid or has expired")
    user = db.get(User, tok.user_id)
    user.password_hash = hash_password(body.new_password)
    tok.used_at = now
    db.execute(update(UserSession).where(UserSession.user_id == user.id, UserSession.revoked_at.is_(None))
               .values(revoked_at=now))
    db.commit()


@router.post("/change-password", status_code=204)
def change_password(body: ChangePasswordIn, user: CurrentUser, db: DB):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    db.commit()
