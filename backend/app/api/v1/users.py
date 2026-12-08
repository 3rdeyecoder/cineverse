from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import delete, func, select

from app.api.deps import DB, CurrentUser
from app.core.security import verify_password
from app.db.models import (Movie, Rating, RecommendationHistory, User, UserEvent, UserInteraction, UserPreference,
                           Watchlist, WatchlistItem)
from app.schemas.api import DeleteAccountIn, MeOut, PreferencesIn, ProfilePatch

router = APIRouter(prefix="/users", tags=["users"])


def me_payload(db, user: User) -> MeOut:
    pref = user.preferences
    stats = {
        "ratings": db.scalar(select(func.count()).select_from(Rating).where(Rating.user_id == user.id)) or 0,
        "watchlist": db.scalar(select(func.count()).select_from(WatchlistItem).join(Watchlist)
                               .where(Watchlist.user_id == user.id)) or 0,
        "liked": db.scalar(select(func.count()).select_from(UserInteraction)
                           .where(UserInteraction.user_id == user.id, UserInteraction.type == "like")) or 0,
    }
    return MeOut(id=user.id, email=user.email, display_name=user.profile.display_name, bio=user.profile.bio,
                 avatar_hue=user.profile.avatar_hue, created_at=user.created_at, stats=stats,
                 preferences={"favorite_genres": pref.favorite_genres if pref else [],
                              "discovery_level": pref.discovery_level if pref else 0.5,
                              "onboarding_complete": pref.onboarding_complete if pref else False})


@router.get("/me", response_model=MeOut)
def me(user: CurrentUser, db: DB):
    return me_payload(db, user)


@router.patch("/me/profile", response_model=MeOut)
def update_profile(body: ProfilePatch, user: CurrentUser, db: DB):
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(user.profile, k, v.strip() if isinstance(v, str) else v)
    db.commit()
    return me_payload(db, user)


@router.put("/me/preferences", response_model=MeOut)
def update_preferences(body: PreferencesIn, user: CurrentUser, db: DB):
    pref = user.preferences or UserPreference(user_id=user.id)
    pref.favorite_genres = body.favorite_genres
    pref.discovery_level = body.discovery_level
    if body.onboarding_complete is not None:
        pref.onboarding_complete = body.onboarding_complete
    db.add(pref)
    db.commit()
    db.refresh(user)
    return me_payload(db, user)


@router.get("/me/export")
def export_data(user: CurrentUser, db: DB):
    """Everything CINEVERSE stores about the user, as JSON."""
    titles = dict(db.execute(select(Movie.id, Movie.title)).all())
    return {
        "account": me_payload(db, user).model_dump(mode="json"),
        "ratings": [{"movie_id": r.movie_id, "title": titles.get(r.movie_id), "rating": float(r.rating),
                     "updated_at": r.updated_at.isoformat()}
                    for r in db.scalars(select(Rating).where(Rating.user_id == user.id))],
        "interactions": [{"movie_id": i.movie_id, "type": i.type, "created_at": i.created_at.isoformat()}
                         for i in db.scalars(select(UserInteraction).where(UserInteraction.user_id == user.id))],
        "watchlist": [{"movie_id": w.movie_id, "note": w.note, "added_at": w.added_at.isoformat()}
                      for w in db.scalars(select(WatchlistItem).join(Watchlist).where(Watchlist.user_id == user.id))],
        "events": [{"type": e.type, "movie_id": e.movie_id, "payload": e.payload, "at": e.created_at.isoformat()}
                   for e in db.scalars(select(UserEvent).where(UserEvent.user_id == user.id))],
        "recommendation_history": [
            {"strategy": h.strategy, "mode": h.mode, "model_version": h.model_version, "items": h.items,
             "at": h.created_at.isoformat()}
            for h in db.scalars(select(RecommendationHistory).where(RecommendationHistory.user_id == user.id))],
    }


@router.delete("/me/history", status_code=204)
def clear_history(user: CurrentUser, db: DB):
    db.execute(delete(UserEvent).where(UserEvent.user_id == user.id))
    db.execute(delete(RecommendationHistory).where(RecommendationHistory.user_id == user.id))
    db.commit()


@router.delete("/me", status_code=204)
def delete_account(body: DeleteAccountIn, user: CurrentUser, db: DB):
    """Permanently deletes the account and (via ON DELETE CASCADE) every row that belongs to it."""
    if not verify_password(body.password, user.password_hash):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Password is incorrect")
    db.delete(user)
    db.commit()
