from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert

from app.api.deps import DB, CurrentUser, Models, OptionalUser
from app.db.models import (INTERACTION_TYPES, Genre, Movie, MovieGenre, MovieMetadata, Rating, UserEvent,
                           UserInteraction, Watchlist, WatchlistItem)
from app.schemas.api import RatingIn, UserMovieState
from app.services.catalog import card, cards_for_indices, detail, fetch_movies
from app.services.model_store import store
from app.services.profiles import load_profile
from cineverse_ml.features.text import clean_text

router = APIRouter(prefix="/movies", tags=["movies"])
SORTS = {"rating": Movie.bayes_rating.desc().nullslast(), "popular": Movie.rating_count.desc(),
         "newest": Movie.year.desc().nullslast(), "oldest": Movie.year.asc().nullslast(), "title": Movie.title.asc()}


def _get(db, movie_id: int) -> Movie:
    m = db.get(Movie, movie_id)
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie not found")
    return m


@router.get("")
def list_movies(db: DB, q: str | None = Query(None, max_length=120), genre: str | None = None,
                decade: int | None = Query(None, ge=1880, le=2030), min_ratings: int = Query(0, ge=0),
                sort: str = Query("rating", pattern="^(rating|popular|newest|oldest|title|relevance)$"),
                page: int = Query(1, ge=1, le=500), page_size: int = Query(24, ge=1, le=100)):
    """Title search uses PostgreSQL trigram similarity (typo-tolerant, index-backed)."""
    stmt = select(Movie)
    if q:
        qn = clean_text(q)
        stmt = stmt.where(or_(Movie.search_title.ilike(f"%{qn}%"), func.similarity(Movie.search_title, qn) > 0.3))
    if genre:
        stmt = stmt.join(MovieGenre, MovieGenre.movie_id == Movie.id).join(Genre).where(Genre.name == genre)
    if decade:
        stmt = stmt.where(Movie.year >= decade, Movie.year < decade + 10)
    if min_ratings:
        stmt = stmt.where(Movie.rating_count >= min_ratings)
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    if q and sort in ("relevance", "rating"):
        qn = clean_text(q)
        order = [func.similarity(Movie.search_title, qn).desc(), Movie.rating_count.desc()]
    else:
        order = [SORTS.get(sort, SORTS["rating"]), Movie.id]
    rows = db.scalars(stmt.order_by(*order).offset((page - 1) * page_size).limit(page_size)).unique().all()
    return {"items": [card(m) for m in rows], "total": total, "page": page, "page_size": page_size}


@router.get("/genres")
def genres(db: DB):
    rows = db.execute(select(Genre.name, func.count(MovieGenre.movie_id)).join(MovieGenre, isouter=True)
                      .group_by(Genre.name).order_by(Genre.name)).all()
    return [{"name": n, "count": c} for n, c in rows]


@router.get("/featured")
def featured(db: DB, m: Models, seed: int | None = None):
    """Hero rotation: highly rated, widely seen films with a strong DNA identity.
    Rotates daily (seeded by date) unless a seed is supplied."""
    import datetime
    import numpy as np
    b = m.bundle
    cat = b.catalog
    pct = cat["bayes_rating"].rank(pct=True).to_numpy()
    pop = cat["rating_count"].rank(pct=True).to_numpy()
    strong = (b.dna.scores.max(axis=1) >= 0.7) & (b.dna.provenance.max(axis=1) == 2)
    pool = np.where((pct >= 0.93) & (pop >= 0.85) & strong)[0]
    rng = np.random.default_rng(seed if seed is not None else int(datetime.date.today().strftime("%Y%m%d")))
    pick = rng.choice(pool, size=min(5, len(pool)), replace=False) if len(pool) else np.arange(5)
    ids = [store.movie_id(int(i)) for i in pick]
    rows = fetch_movies(db, ids)
    return [detail(rows[i]) for i in ids if i in rows]


@router.get("/{movie_id}")
def get_movie(movie_id: int, db: DB, user: OptionalUser):
    m = _get(db, movie_id)
    if user:
        db.add(UserEvent(user_id=user.id, type="view", movie_id=movie_id))
        db.commit()
    return detail(m)


@router.get("/{movie_id}/similar")
def similar(movie_id: int, db: DB, m: Models, limit: int = Query(12, ge=1, le=30)):
    i = m.idx(movie_id)
    if i is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie is not in the modelled catalogue")
    b = m.bundle
    nb, sc = b.content.neighbors[i][:limit], b.content.neighbor_scores[i][:limit]
    cards = {c["id"]: c for c in cards_for_indices(db, nb.tolist())}
    out = []
    for j, s in zip(nb.tolist(), sc.tolist()):
        mid = m.movie_id(j)
        if mid in cards:
            ex = b.content.explain_pair(i, j)
            out.append({**cards[mid], "similarity": round(float(s), 4), "reasons": ex["reasons"][:3]})
    return {"movie_id": movie_id, "items": out,
            "note": "Similarity compares recorded characteristics (genres, tag genome, tags, DNA, text). "
                    "It is not a judgement of quality."}


@router.get("/{movie_id}/compare/{other_id}")
def compare(movie_id: int, other_id: int, m: Models):
    i, j = m.idx(movie_id), m.idx(other_id)
    if i is None or j is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie is not in the modelled catalogue")
    return m.bundle.content.explain_pair(i, j)


@router.get("/{movie_id}/why")
def why(movie_id: int, db: DB, m: Models, user: OptionalUser):
    """'Why You Might Like This Movie' - grounded in the user's own ratings when signed in."""
    i = m.idx(movie_id)
    if i is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie is not in the modelled catalogue")
    b = m.bundle
    reasons: list[dict] = []
    if user:
        prof = load_profile(db, user.id, exclude_watchlist=False)
        eff = prof.effective_ratings()
        liked = [k for k, r in eff.items() if r >= 4.0 and k != i]
        if liked:
            sims = b.content.similarity_rows(__import__("numpy").array(liked))[:, i]
            order = sims.argsort()[::-1][:3]
            for o in order:
                if sims[o] < 0.25:
                    continue
                k = liked[o]
                ex = b.content.explain_pair(k, i)
                reasons.append({"type": "your_ratings", "anchor_movie_id": m.movie_id(k),
                                "anchor_title": b.titles[k], "anchor_rating": eff[k],
                                "similarity": round(float(sims[o]), 3), "details": ex["reasons"][:3]})
            ik, _ = b.item_knn.score_profile({k: eff[k] for k in eff})
            if ik[i] > 0:
                reasons.append({"type": "collaborative", "details": [
                    "People whose ratings resemble yours rated this above their own average."]})
        if prof.preferred_genres:
            hit = sorted(b.genre_sets[i] & set(prof.preferred_genres))
            if hit:
                reasons.append({"type": "preferences", "details": [f"In your favourite genres: {', '.join(hit)}"]})
        if not eff:
            reasons.append({"type": "info", "details": ["Rate a few movies and this section will compare it with "
                                                        "films you already love."]})
    dna = [d for d in m.dna(i) if d["score"] >= 0.6 and d["provenance"] != "none"]
    if dna:
        reasons.append({"type": "dna", "details": [
            f"{d['label']} ({d['score']:.0%}, {'from the tag genome / viewer tags' if d['provenance'] == 'observed' else 'model estimate'})"
            for d in sorted(dna, key=lambda d: -d["score"])[:3]]})
    cnt = int(b.catalog["rating_count"].iat[i])
    top = max(1, math.ceil(100 - float(b.catalog["bayes_rating"].rank(pct=True).iat[i]) * 100))
    cat = b.catalog
    if "content_only" in cat and bool(cat["content_only"].iat[i]):
        qs = cat["quality_source"].iat[i]
        votes = cat["tmdb_vote_count"].iat[i]
        reasons.append({"type": "community", "details": [
            "Released after the MovieLens data was collected, so it is recommended on its content (plot, cast, "
            "keywords, genres) rather than on viewing patterns."] + ([
            f"{float(cat['bayes_rating'].iat[i]):.2f} estimated from {int(votes):,} TMDB votes, calibrated to the "
            f"MovieLens scale (top {top}% of the catalogue)"] if qs == "tmdb" else [])})
    else:
        reasons.append({"type": "community", "details": [
            f"{float(cat['bayes_rating'].iat[i]):.2f} Bayesian-weighted rating from {cnt:,} MovieLens ratings "
            f"(top {top}% of the catalogue)"]})
    return {"movie_id": movie_id, "personalized": bool(user), "reasons": reasons}


# ---------------------------------------------------------------- user state & actions
@router.get("/{movie_id}/me", response_model=UserMovieState)
def my_state(movie_id: int, user: CurrentUser, db: DB):
    r = db.scalar(select(Rating.rating).where(Rating.user_id == user.id, Rating.movie_id == movie_id))
    types = set(db.scalars(select(UserInteraction.type).where(UserInteraction.user_id == user.id,
                                                              UserInteraction.movie_id == movie_id)))
    wl = db.scalar(select(func.count()).select_from(WatchlistItem).join(Watchlist).where(
        Watchlist.user_id == user.id, WatchlistItem.movie_id == movie_id))
    return UserMovieState(rating=float(r) if r is not None else None, liked="like" in types,
                          disliked="dislike" in types, watched="watched" in types, favorite="favorite" in types,
                          not_interested="not_interested" in types, in_watchlist=bool(wl))


@router.put("/{movie_id}/rating", response_model=UserMovieState)
def rate(movie_id: int, body: RatingIn, user: CurrentUser, db: DB):
    _get(db, movie_id)
    stmt = insert(Rating).values(user_id=user.id, movie_id=movie_id, rating=body.rating)
    db.execute(stmt.on_conflict_do_update(constraint="uq_ratings_user_movie",
                                          set_={"rating": body.rating, "updated_at": func.now()}))
    # a rating implies the movie was watched
    db.execute(insert(UserInteraction).values(user_id=user.id, movie_id=movie_id, type="watched")
               .on_conflict_do_nothing())
    db.add(UserEvent(user_id=user.id, type="rate", movie_id=movie_id, payload={"rating": body.rating}))
    db.commit()
    return my_state(movie_id, user, db)


@router.delete("/{movie_id}/rating", response_model=UserMovieState)
def unrate(movie_id: int, user: CurrentUser, db: DB):
    db.execute(delete(Rating).where(Rating.user_id == user.id, Rating.movie_id == movie_id))
    db.commit()
    return my_state(movie_id, user, db)


@router.put("/{movie_id}/interactions/{kind}", response_model=UserMovieState)
def set_interaction(movie_id: int, kind: str, user: CurrentUser, db: DB):
    if kind not in INTERACTION_TYPES:
        raise HTTPException(422, f"kind must be one of {INTERACTION_TYPES}")
    _get(db, movie_id)
    opposite = {"like": "dislike", "dislike": "like"}.get(kind)
    if opposite:
        db.execute(delete(UserInteraction).where(UserInteraction.user_id == user.id,
                                                 UserInteraction.movie_id == movie_id,
                                                 UserInteraction.type == opposite))
    db.execute(insert(UserInteraction).values(user_id=user.id, movie_id=movie_id, type=kind)
               .on_conflict_do_nothing())
    db.add(UserEvent(user_id=user.id, type=kind, movie_id=movie_id))
    db.commit()
    return my_state(movie_id, user, db)


@router.delete("/{movie_id}/interactions/{kind}", response_model=UserMovieState)
def clear_interaction(movie_id: int, kind: str, user: CurrentUser, db: DB):
    if kind not in INTERACTION_TYPES:
        raise HTTPException(422, f"kind must be one of {INTERACTION_TYPES}")
    db.execute(delete(UserInteraction).where(UserInteraction.user_id == user.id, UserInteraction.movie_id == movie_id,
                                             UserInteraction.type == kind))
    db.commit()
    return my_state(movie_id, user, db)


_ = MovieMetadata  # imported for relationship registration
