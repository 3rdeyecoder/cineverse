"""Turning database rows + model data into API payloads."""
from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Movie
from app.services.model_store import store


def image_url(path: str | None, size: str) -> str | None:
    return f"{get_settings().tmdb_image_base}/{size}{path}" if path else None


def card(m: Movie) -> dict:
    i = store.idx(m.id) if store.ready else None
    meta = m.meta
    return {
        "id": m.id, "title": m.title, "year": m.year, "genres": [g.name for g in m.genres],
        "runtime": meta.runtime if meta else None,
        "poster_url": image_url(meta.poster_path, "w342") if meta else None,
        "backdrop_url": image_url(meta.backdrop_path, "w1280") if meta else None,
        "bayes_rating": round(m.bayes_rating, 3) if m.bayes_rating is not None else None,
        "rating_mean": round(m.rating_mean, 3) if m.rating_mean is not None else None,
        "rating_count": m.rating_count,
        "top_traits": store.top_traits(i) if i is not None else [],
        "dna_scores": store.dna_scores(i) if i is not None else {},
        "content_only": m.content_only,
        "quality_source": m.quality_source,
    }


def detail(m: Movie) -> dict:
    out = card(m)
    meta = m.meta
    i = store.idx(m.id) if store.ready else None
    out.update({
        "overview": meta.overview if meta else None,
        "director": meta.director if meta else None,
        "cast": (meta.cast_names or []) if meta else [],
        "keywords": (meta.keywords or []) if meta else [],
        "community_tags": [tuple(x) for x in (meta.community_tags or [])] if meta else [],
        "genome_tags": (meta.genome_tags or []) if meta else [],
        "certification": meta.certification if meta else None,
        "tmdb_vote_average": meta.tmdb_vote_average if meta else None,
        "tmdb_vote_count": meta.tmdb_vote_count if meta else None,
        "imdb_id": m.imdb_id, "tmdb_id": m.tmdb_id,
        "metadata_source": meta.metadata_source if meta else "movielens",
        "dna": store.dna(i) if i is not None else [],
        "cluster": store.cluster_of(i) if i is not None else None,
        "in_catalog_model": i is not None,
    })
    return out


def fetch_movies(db: Session, ids: Iterable[int]) -> dict[int, Movie]:
    ids = list(dict.fromkeys(int(x) for x in ids))
    if not ids:
        return {}
    rows = db.scalars(select(Movie).where(Movie.id.in_(ids))).unique().all()
    return {m.id: m for m in rows}


def cards_for_indices(db: Session, indices: Iterable[int]) -> list[dict]:
    """Model indices -> ordered movie cards (movies missing from the DB are skipped)."""
    mids = [store.movie_id(i) for i in indices]
    rows = fetch_movies(db, mids)
    return [card(rows[mid]) for mid in mids if mid in rows]
