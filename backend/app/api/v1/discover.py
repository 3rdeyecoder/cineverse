"""Natural-language discovery, collections, personalised recommendations and the watchlist."""
from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from app.api.deps import DB, CurrentUser, Models, OptionalUser
from app.core.observability import rate_limit
from app.db.models import RecommendationHistory, UserEvent, Watchlist, WatchlistItem
from app.schemas.api import SearchIn, WatchlistIn, WatchlistPatch
from app.services.catalog import card, cards_for_indices, fetch_movies
from app.services.model_store import store
from app.services.profiles import load_profile
from cineverse_ml.models.hybrid import STRATEGIES
from cineverse_ml.models.search import REFINEMENTS

router = APIRouter(tags=["discovery"])

EXAMPLES = [
    "Find me a mind-bending science fiction movie.",
    "I want a movie that makes me emotional but also challenges my thinking.",
    "Give me something like Gone Girl with psychological tension and unpredictable storytelling.",
    "Find a visually beautiful film with an unusual narrative.",
    "Recommend a hidden gem from the last decade.",
    "I want something similar to Interstellar, but more emotionally intense.",
]


@router.get("/discover/options")
def options():
    return {"refinements": [{"key": k, "label": v} for k, v in REFINEMENTS.items()], "examples": EXAMPLES}


@router.post("/discover/search", dependencies=[Depends(rate_limit("search"))])
def search(body: SearchIn, db: DB, m: Models, user: OptionalUser):
    b = m.bundle
    personal, exclude = None, set()
    if user:
        prof = load_profile(db, user.id, exclude_watchlist=False)
        eff = prof.effective_ratings()
        if body.exclude_rated:
            exclude = set(prof.ratings) | prof.disliked | {i for i in prof.exclude}
        if sum(1 for r in eff.values() if r >= 4) >= 3:
            personal, _ = b.content.score_profile(eff)
    res = b.search_engine().search(body.query, body.refinements, body.limit, personal=personal, exclude=exclude)
    cards = {c["id"]: c for c in cards_for_indices(db, [r["index"] for r in res["results"]])}
    items = []
    for r in res["results"]:
        mid = m.movie_id(r["index"])
        if mid in cards:
            items.append({**cards[mid], "score": r["score"], "breakdown": r["breakdown"],
                          "reasons": r["explanation"]})
    if user:
        db.add(UserEvent(user_id=user.id, type="search", payload={"query": body.query,
                                                                  "refinements": body.refinements}))
        db.commit()
    return {"query": body.query, "interpretation": res["interpretation"], "notices": res["notices"],
            "weights": res["weights"], "items": items, "candidates_considered": res["candidates_considered"],
            "personalized": personal is not None}


# ----------------------------------------------------------------- collections
@router.get("/collections")
def collections(db: DB, m: Models, preview: int = Query(8, ge=0, le=24)):
    cols = m.bundle.collections
    preview_idx = {c["slug"]: c["items"][:preview] for c in cols}
    all_cards = {c["id"]: c for c in cards_for_indices(db, [i for v in preview_idx.values() for i in v])}
    out = []
    for c in cols:
        items = [all_cards[m.movie_id(i)] for i in preview_idx[c["slug"]] if m.movie_id(i) in all_cards]
        out.append({k: c[k] for k in ("slug", "title", "tagline", "rule")} | {"count": len(c["items"]),
                                                                              "items": items})
    return out


@router.get("/collections/{slug}")
def collection(slug: str, db: DB, m: Models, page: int = Query(1, ge=1), page_size: int = Query(24, ge=1, le=60)):
    c = next((x for x in m.bundle.collections if x["slug"] == slug), None)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Collection not found")
    chunk = c["items"][(page - 1) * page_size: page * page_size]
    return {k: c[k] for k in ("slug", "title", "tagline", "rule")} | {
        "total": len(c["items"]), "page": page, "page_size": page_size, "items": cards_for_indices(db, chunk)}


# ----------------------------------------------------------------- recommendations
@router.get("/recommendations")
def recommendations(user: CurrentUser, db: DB, m: Models,
                    strategy: str = Query("hybrid", pattern="^(" + "|".join(STRATEGIES) + ")$"),
                    limit: int = Query(20, ge=1, le=50), diversify: bool = True):
    prof = load_profile(db, user.id)
    res = m.bundle.recommender().recommend(prof, limit, strategy, diversify=diversify)
    cards = {c["id"]: c for c in cards_for_indices(db, [it["index"] for it in res["items"]])}
    items = []
    for it in res["items"]:
        mid = m.movie_id(it["index"])
        if mid not in cards:
            continue
        ex = it["explanation"]
        reasons = []
        for r in ex["reasons"]:
            r = dict(r)
            if "evidence_index" in r:
                r["evidence_movie_id"] = m.movie_id(r.pop("evidence_index"))
            reasons.append(r)
        items.append({**cards[mid], "score": it["score"], "breakdown": it["breakdown"],
                      "primary_signal": ex["primary_signal"], "discovery": ex["discovery"], "reasons": reasons})
    db.add(RecommendationHistory(user_id=user.id, model_version=m.bundle.version, strategy=strategy, mode=res["mode"],
                                 items=[{"movie_id": i["id"], "score": i["score"],
                                         "primary_signal": i["primary_signal"]} for i in items]))
    db.commit()
    return {"mode": res["mode"], "strategy": strategy, "n_ratings": res["n_ratings"], "weights": res["weights"],
            "notes": res.get("notes", []),
            "model_version": m.bundle.version, "items": items}


@router.get("/recommendations/onboarding")
def onboarding(db: DB, m: Models, user: OptionalUser, genres: str | None = None,
               limit: int = Query(24, ge=6, le=60), seed: int = Query(0, ge=0),
               skip: str | None = Query(None, max_length=8000)):
    """Well-known films spread across the discovered clusters, for quick first ratings.

    Signed-in users never see films they already rated, liked, disliked or dismissed, so the
    list keeps refilling as they rate.  Every fourth pick is a recent release (by TMDB votes)
    when the catalogue has them, and confirmed stand-up specials are left out.

    ``seed`` > 0 shuffles the picks (a fresh mix of still well-known films); ``skip`` is a
    comma-separated list of movie ids the user marked "haven't seen", left out of this batch."""
    b = m.bundle
    cat = b.catalog
    counts = cat["rating_count"].to_numpy()
    wanted = set(genres.split(",")) if genres else set()
    seen: set[int] = set()
    if user:
        prof = load_profile(db, user.id, exclude_watchlist=False)
        seen = set(prof.ratings) | prof.liked | prof.disliked | prof.favorites | prof.exclude
    if skip:
        ids = {int(x) for x in skip.split(",") if x.strip().isdigit()}
        idx = b.index_of()
        seen |= {idx[i] for i in ids if i in idx}
    standup = (getattr(b, "formats", None) or {}).get("standup")

    def ok(i: int) -> bool:
        return i not in seen and (not wanted or bool(b.genre_sets[i] & wanted)) and \
            (standup is None or standup[i] < 1.0)

    buckets: dict[int, list[int]] = {}
    for i in np.argsort(-counts)[:4000]:
        i = int(i)
        if ok(i):
            buckets.setdefault(int(b.clusters["cluster_of"][i]), []).append(i)
    rng = np.random.default_rng(seed) if seed else None
    if rng is not None:
        # keep popularity in play: shuffle within each cluster, but in popularity tiers of 40
        for c, items in buckets.items():
            buckets[c] = [i for k in range(0, len(items), 40)
                          for i in rng.permutation(items[k:k + 40]).tolist()]
    recent: list[int] = []
    if "content_only" in cat and "tmdb_vote_count" in cat:
        co = np.where(cat["content_only"].to_numpy())[0]
        votes = np.nan_to_num(cat["tmdb_vote_count"].astype("float").to_numpy())
        recent = [int(i) for i in co[np.argsort(-votes[co])] if ok(int(i))]
        if rng is not None:
            recent = [i for k in range(0, len(recent), 20) for i in rng.permutation(recent[k:k + 20]).tolist()]
    picks: list[int] = []
    while len(picks) < limit and (any(buckets.values()) or recent):
        for c in sorted(buckets):
            if len(picks) >= limit:
                break
            if recent and len(picks) % 4 == 3:
                picks.append(recent.pop(0))
            elif buckets[c]:
                picks.append(buckets[c].pop(0))
        if not any(buckets.values()) and recent and len(picks) < limit:
            picks.append(recent.pop(0))
    return {"items": cards_for_indices(db, picks)}


# ----------------------------------------------------------------- watchlist
def _default_watchlist(db, user_id: int) -> Watchlist:
    wl = db.scalar(select(Watchlist).where(Watchlist.user_id == user_id, Watchlist.is_default.is_(True)))
    if wl is None:
        wl = Watchlist(user_id=user_id, name="My Watchlist", is_default=True)
        db.add(wl)
        db.commit()
    return wl


@router.get("/watchlist")
def get_watchlist(user: CurrentUser, db: DB, sort: str = Query("added", pattern="^(added|rating|year|title)$")):
    wl = _default_watchlist(db, user.id)
    rows = db.execute(select(WatchlistItem).where(WatchlistItem.watchlist_id == wl.id)
                      .order_by(WatchlistItem.added_at.desc())).scalars().all()
    movies = fetch_movies(db, [r.movie_id for r in rows])
    items = [{**card(movies[r.movie_id]), "note": r.note, "added_at": r.added_at.isoformat()}
             for r in rows if r.movie_id in movies]
    key = {"rating": lambda x: -(x["bayes_rating"] or 0), "year": lambda x: -(x["year"] or 0),
           "title": lambda x: x["title"].lower()}.get(sort)
    if key:
        items.sort(key=key)
    return {"id": wl.id, "name": wl.name, "items": items, "total": len(items)}


@router.post("/watchlist", status_code=201)
def add_watchlist(body: WatchlistIn, user: CurrentUser, db: DB):
    if not fetch_movies(db, [body.movie_id]):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie not found")
    wl = _default_watchlist(db, user.id)
    db.execute(insert(WatchlistItem).values(watchlist_id=wl.id, movie_id=body.movie_id, note=body.note)
               .on_conflict_do_nothing())
    db.add(UserEvent(user_id=user.id, type="watchlist_add", movie_id=body.movie_id))
    db.commit()
    return {"movie_id": body.movie_id, "in_watchlist": True}


@router.patch("/watchlist/{movie_id}")
def note_watchlist(movie_id: int, body: WatchlistPatch, user: CurrentUser, db: DB):
    wl = _default_watchlist(db, user.id)
    item = db.scalar(select(WatchlistItem).where(WatchlistItem.watchlist_id == wl.id,
                                                 WatchlistItem.movie_id == movie_id))
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not in watchlist")
    item.note = body.note
    db.commit()
    return {"movie_id": movie_id, "note": item.note}


@router.delete("/watchlist/{movie_id}", status_code=204)
def remove_watchlist(movie_id: int, user: CurrentUser, db: DB):
    wl = _default_watchlist(db, user.id)
    db.execute(delete(WatchlistItem).where(WatchlistItem.watchlist_id == wl.id, WatchlistItem.movie_id == movie_id))
    db.commit()


_ = (func, store)
