"""Personal insights.  Every section declares the minimum data it needs and reports
`available: false` with a reason instead of drawing conclusions from too little data."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Movie, MovieMetadata, Rating, UserEvent, UserInteraction
from app.services.model_store import store
from cineverse_ml.dna.lexicon import DNA_DIMENSIONS

MIN_SUMMARY = 3
MIN_DISTRIBUTION = 5
MIN_GENRES = 5
MIN_DECADES = 5
MIN_RUNTIME = 5
MIN_DIRECTOR_FILMS = 2
MIN_TIMELINE = 8
MIN_SIMILARITY = 5


def _need(n: int, have: int, what: str) -> dict:
    return {"available": False, "reason": f"Rate at least {n} {what} to unlock this (you have {have}).",
            "needed": n, "have": have}


def build_insights(db: Session, user_id: int) -> dict:
    rows = db.execute(
        select(Rating.movie_id, Rating.rating, Rating.created_at, Rating.updated_at, Movie.year, Movie.title,
               MovieMetadata.runtime, MovieMetadata.director)
        .join(Movie, Movie.id == Rating.movie_id).outerjoin(MovieMetadata, MovieMetadata.movie_id == Movie.id)
        .where(Rating.user_id == user_id).order_by(Rating.created_at)).all()
    n = len(rows)
    ratings = np.array([float(r.rating) for r in rows]) if rows else np.zeros(0)
    movies = {m.id: m for m in db.scalars(select(Movie).where(Movie.id.in_([r.movie_id for r in rows]))).unique()}
    inter = Counter(t for (t,) in db.execute(select(UserInteraction.type).where(UserInteraction.user_id == user_id)))
    out: dict = {"n_ratings": n, "interactions": dict(inter)}

    out["summary"] = (_need(MIN_SUMMARY, n, "movies") if n < MIN_SUMMARY else {
        "available": True, "average_rating": round(float(ratings.mean()), 2),
        "median_rating": float(np.median(ratings)), "std_rating": round(float(ratings.std()), 2),
        "share_4_plus": round(float((ratings >= 4).mean()), 3)})

    if n < MIN_DISTRIBUTION:
        out["distribution"] = _need(MIN_DISTRIBUTION, n, "movies")
    else:
        bins = [x / 2 for x in range(1, 11)]
        c = Counter(float(x) for x in ratings)
        catalog_mean = None
        if store.ready:
            catalog_mean = round(float(store.bundle.model_card["rating_stats"]["global_mean"]), 2)
        out["distribution"] = {"available": True, "bins": [{"rating": b, "count": c.get(b, 0)} for b in bins],
                               "community_mean": catalog_mean}

    genre_r: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for g in movies[r.movie_id].genres:
            genre_r[g.name].append(float(r.rating))
    if n < MIN_GENRES:
        out["genres"] = _need(MIN_GENRES, n, "movies")
        out["heatmap"] = _need(MIN_GENRES, n, "movies")
    else:
        mean_all = float(ratings.mean())
        out["genres"] = {"available": True, "items": sorted([
            {"genre": g, "count": len(v), "mean": round(float(np.mean(v)), 2),
             "lift": round(float(np.mean(v)) - mean_all, 2), "low_confidence": len(v) < 3}
            for g, v in genre_r.items()], key=lambda x: -x["count"])}
        buckets = ["0.5–2", "2.5–3", "3.5", "4", "4.5–5"]

        def bucket(x: float) -> str:
            return buckets[0] if x <= 2 else buckets[1] if x <= 3 else buckets[2] if x == 3.5 else \
                buckets[3] if x == 4 else buckets[4]
        cells = Counter()
        for r in rows:
            for g in movies[r.movie_id].genres:
                cells[(g.name, bucket(float(r.rating)))] += 1
        top_g = [x["genre"] for x in out["genres"]["items"][:8]]
        out["heatmap"] = {"available": True, "genres": top_g, "buckets": buckets,
                          "cells": [{"genre": g, "bucket": b, "count": cells.get((g, b), 0)} for g in top_g
                                    for b in buckets]}

    years = [r.year for r in rows if r.year]
    if len(years) < MIN_DECADES:
        out["decades"] = _need(MIN_DECADES, len(years), "movies with a known year")
    else:
        dec: dict[int, list[float]] = defaultdict(list)
        for r in rows:
            if r.year:
                dec[r.year // 10 * 10].append(float(r.rating))
        out["decades"] = {"available": True, "items": [
            {"decade": f"{d}s", "count": len(v), "mean": round(float(np.mean(v)), 2)} for d, v in sorted(dec.items())]}

    rts = [(r.runtime, float(r.rating)) for r in rows if r.runtime]
    if len(rts) < MIN_RUNTIME:
        out["runtime"] = {**_need(MIN_RUNTIME, len(rts), "movies with known runtime"),
                          "note": "Runtime comes from TMDB metadata; it is unavailable until TMDB enrichment has run."}
    else:
        rt = np.array([x for x, _ in rts])
        out["runtime"] = {"available": True, "median_minutes": int(np.median(rt)),
                          "points": [{"runtime": int(x), "rating": y} for x, y in rts],
                          "liked_median_minutes": int(np.median([x for x, y in rts if y >= 4] or rt))}

    dirs: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.director:
            dirs[r.director].append(float(r.rating))
    top_dirs = [{"director": d, "count": len(v), "mean": round(float(np.mean(v)), 2)}
                for d, v in dirs.items() if len(v) >= MIN_DIRECTOR_FILMS]
    out["directors"] = ({"available": True, "items": sorted(top_dirs, key=lambda x: (-x["count"], -x["mean"]))[:10]}
                        if top_dirs else {"available": False, "reason": "Shown once you have rated at least two films "
                                          "by the same director (director data comes from TMDB metadata)."})

    if n < MIN_TIMELINE:
        out["timeline"] = _need(MIN_TIMELINE, n, "movies")
    else:
        pts = [{"date": r.updated_at.isoformat(), "rating": float(r.rating), "title": r.title} for r in rows]
        window = 5
        rolling = [round(float(np.mean(ratings[max(0, i - window + 1):i + 1])), 2) for i in range(n)]
        out["timeline"] = {"available": True, "points": pts, "rolling_mean": rolling, "window": window}

    out["dna"] = _dna_and_similarity(rows)
    events = db.execute(select(UserEvent.type, func.count()).where(UserEvent.user_id == user_id)
                        .group_by(UserEvent.type)).all()
    recent = db.execute(select(UserEvent.type, UserEvent.movie_id, UserEvent.payload, UserEvent.created_at, Movie.title)
                        .outerjoin(Movie, Movie.id == UserEvent.movie_id)
                        .where(UserEvent.user_id == user_id).order_by(UserEvent.created_at.desc()).limit(15)).all()
    out["discovery"] = {"available": bool(events), "counts": {t: c for t, c in events},
                        "recent": [{"type": t, "movie_id": m, "title": title, "payload": p, "at": a.isoformat()}
                                   for t, m, p, a, title in recent]}
    out["generated_at"] = datetime.now(timezone.utc).isoformat()
    return out


def _dna_and_similarity(rows) -> dict:
    if not store.ready:
        return {"available": False, "reason": "Model not loaded."}
    liked = [store.idx(r.movie_id) for r in rows if float(r.rating) >= 4.0]
    liked = [i for i in liked if i is not None]
    if len(liked) < MIN_SIMILARITY:
        return _need(MIN_SIMILARITY, len(liked), "movies 4★ or higher")
    b = store.bundle
    L = np.array(liked)
    prof = b.dna.scores[L].mean(axis=0)
    cat = b.dna.scores.mean(axis=0)
    S = b.content.similarity_rows(L)[:, L]
    k = len(L)
    within = float((S.sum() - np.trace(S)) / (k * (k - 1)))
    rng = np.random.default_rng(0)
    rand = rng.choice(len(b.titles), size=(20, k))
    base = []
    for row in rand:
        Sr = b.content.similarity_rows(row)[:, row]
        base.append(float((Sr.sum() - np.trace(Sr)) / (k * (k - 1))))
    base_m = float(np.mean(base))
    clusters = Counter(int(b.clusters["cluster_of"][i]) for i in L if b.clusters["cluster_of"][i] >= 0)
    labels = {d["id"]: d["label"] for d in b.cluster_descriptions}
    return {
        "available": True,
        "profile": [{"key": d.key, "label": d.label, "you": round(float(prof[j]), 3), "catalog": round(float(cat[j]), 3)}
                    for j, d in enumerate(DNA_DIMENSIONS)],
        "within_similarity": round(within, 3), "random_baseline": round(base_m, 3),
        "consistency": "focused" if within > base_m * 1.5 else "eclectic" if within < base_m * 1.15 else "balanced",
        "explanation": (f"The movies you rated 4★+ are on average {within:.2f} similar to each other, versus "
                        f"{base_m:.2f} for random sets of the same size from the catalogue."),
        "clusters": [{"id": c, "label": labels.get(c, f"Group {c + 1}"), "count": n} for c, n in clusters.most_common()],
    }
