"""Build the recommender's UserProfile from a CINEVERSE user's own data."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Rating, UserInteraction, UserPreference, Watchlist, WatchlistItem
from app.services.model_store import store
from cineverse_ml.models.hybrid import UserProfile


def load_profile(db: Session, user_id: int, exclude_watchlist: bool = True) -> UserProfile:
    p = UserProfile()
    for mid, r in db.execute(select(Rating.movie_id, Rating.rating).where(Rating.user_id == user_id)):
        i = store.idx(mid)
        if i is not None:
            p.ratings[i] = float(r)
    for mid, t in db.execute(select(UserInteraction.movie_id, UserInteraction.type)
                             .where(UserInteraction.user_id == user_id)):
        i = store.idx(mid)
        if i is None:
            continue
        if t == "like":
            p.liked.add(i)
        elif t == "dislike":
            p.disliked.add(i)
        elif t == "favorite":
            p.favorites.add(i)
        elif t in ("watched", "not_interested"):
            p.exclude.add(i)
    if exclude_watchlist:
        q = select(WatchlistItem.movie_id).join(Watchlist).where(Watchlist.user_id == user_id)
        for (mid,) in db.execute(q):
            i = store.idx(mid)
            if i is not None:
                p.exclude.add(i)
    pref = db.get(UserPreference, user_id)
    if pref:
        p.preferred_genres = list(pref.favorite_genres or [])
    return p
