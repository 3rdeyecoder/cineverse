from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import decode_access_token
from app.db.models import User
from app.db.session import get_db
from app.services.model_store import ModelStore, store

DB = Annotated[Session, Depends(get_db)]


def _user_from_header(db: Session, authorization: str | None) -> User | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    uid = decode_access_token(authorization.split(" ", 1)[1].strip())
    if uid is None:
        return None
    user = db.get(User, uid)
    return user if user and user.is_active else None


def current_user(db: DB, authorization: Annotated[str | None, Header()] = None) -> User:
    user = _user_from_header(db, authorization)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated",
                            headers={"WWW-Authenticate": "Bearer"})
    return user


def optional_user(db: DB, authorization: Annotated[str | None, Header()] = None) -> User | None:
    return _user_from_header(db, authorization)


def models() -> ModelStore:
    if not store.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "Recommendation models are not loaded yet. Run the training pipeline "
                            "(see README > Model training).")
    return store


CurrentUser = Annotated[User, Depends(current_user)]
OptionalUser = Annotated[User | None, Depends(optional_user)]
Models = Annotated[ModelStore, Depends(models)]
