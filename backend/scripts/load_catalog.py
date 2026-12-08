"""Load the active model bundle's catalogue into PostgreSQL and register the model version
and any experiment records.  Idempotent: safe to re-run after every `train`.

    python -m scripts.load_catalog
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete, select, text, update

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.models import Genre, ModelExperiment, ModelVersion, Movie, MovieGenre, MovieMetadata  # noqa: E402
from app.db.session import get_sessionmaker  # noqa: E402
from cineverse_ml.config import get_paths  # noqa: E402
from cineverse_ml.dna.lexicon import MOVIELENS_GENRES  # noqa: E402
from cineverse_ml.features.text import clean_text  # noqa: E402
from cineverse_ml.train import load_bundle  # noqa: E402


def _none(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if v is pd.NA:
        return None
    return v


def _list(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    out = list(v)
    return out or None


def load(batch: int = 2000, bundle=None) -> None:
    bundle = bundle or load_bundle()
    paths = get_paths()
    cat = bundle.catalog
    Session = get_sessionmaker()
    top_tags = bundle.dna.top_tags
    genome_top = bundle.features.genome_top or [[] for _ in range(len(cat))]
    cluster_of = bundle.clusters["cluster_of"]
    with Session() as db:
        existing = {g.name: g.id for g in db.scalars(select(Genre))}
        for i, name in enumerate(MOVIELENS_GENRES, start=1):
            if name not in existing:
                db.add(Genre(id=i, name=name))
        db.commit()
        gid = {g.name: g.id for g in db.scalars(select(Genre))}

        keep = set(int(x) for x in cat["movie_id"])
        db.execute(text("CREATE TEMP TABLE keep_ids (id int primary key) ON COMMIT DROP"))
        db.execute(text("INSERT INTO keep_ids SELECT unnest(:ids)"), {"ids": list(keep)})
        # movies dropped from the catalogue are removed only if no user data references them
        db.execute(text("""DELETE FROM movies m WHERE NOT EXISTS (SELECT 1 FROM keep_ids k WHERE k.id = m.id)
                           AND NOT EXISTS (SELECT 1 FROM ratings r WHERE r.movie_id = m.id)
                           AND NOT EXISTS (SELECT 1 FROM watchlist_items w WHERE w.movie_id = m.id)
                           AND NOT EXISTS (SELECT 1 FROM user_interactions u WHERE u.movie_id = m.id)"""))
        db.commit()

        from sqlalchemy.dialects.postgresql import insert
        rows_m, rows_meta, rows_g = [], [], []
        for i, r in enumerate(cat.itertuples(index=False)):
            mid = int(r.movie_id)
            rows_m.append(dict(id=mid, title=str(r.title), year=_none(r.year), tmdb_id=_none(r.tmdb_id),
                               imdb_id=_none(r.imdb_id), rating_count=int(r.rating_count),
                               rating_mean=_none(float(r.rating_mean)) if r.rating_mean == r.rating_mean else None,
                               bayes_rating=float(r.bayes_rating), popularity_pct=float(r.popularity_pct),
                               cluster_id=int(cluster_of[i]) if cluster_of[i] >= 0 else None,
                               content_only=bool(getattr(r, "content_only", False)),
                               quality_source=str(getattr(r, "quality_source", "movielens") or "movielens"),
                               search_title=clean_text(r.title)))
            rows_meta.append(dict(movie_id=mid, overview=_none(r.overview), runtime=_none(r.runtime),
                                  director=_none(r.director), cast_names=_list(r.cast), keywords=_list(r.keywords),
                                  community_tags=[[t, c] for t, c in top_tags[i]] or None,
                                  genome_tags=genome_top[i] or None, poster_path=_none(r.poster_path),
                                  backdrop_path=_none(r.backdrop_path), certification=_none(r.certification),
                                  tmdb_vote_average=_none(r.tmdb_vote_average),
                                  tmdb_vote_count=_none(r.tmdb_vote_count),
                                  metadata_source=_none(r.metadata_source) or "movielens"))
            rows_g += [dict(movie_id=mid, genre_id=gid[g]) for g in r.genres if g in gid]
        for s in range(0, len(rows_m), batch):
            chunk = rows_m[s:s + batch]
            stmt = insert(Movie).values(chunk)
            db.execute(stmt.on_conflict_do_update(index_elements=[Movie.id], set_={
                c: stmt.excluded[c] for c in chunk[0] if c != "id"}))
            chunk = rows_meta[s:s + batch]
            stmt = insert(MovieMetadata).values(chunk)
            db.execute(stmt.on_conflict_do_update(index_elements=[MovieMetadata.movie_id], set_={
                c: stmt.excluded[c] for c in chunk[0] if c != "movie_id"}))
        db.execute(delete(MovieGenre).where(MovieGenre.movie_id.in_(list(keep))))
        for s in range(0, len(rows_g), 10000):
            db.execute(insert(MovieGenre).values(rows_g[s:s + 10000]).on_conflict_do_nothing())
        db.commit()
        print(f"movies upserted: {len(rows_m)}")

        db.execute(update(ModelVersion).values(is_active=False))
        mv = db.scalar(select(ModelVersion).where(ModelVersion.version == bundle.version))
        card = json.loads(json.dumps(bundle.model_card, default=str))
        if mv is None:
            db.add(ModelVersion(version=bundle.version, dataset_version=bundle.dataset_version,
                                config_hash=card["config_hash"], artifact_path=str(paths.artifacts / bundle.version),
                                is_active=True, synthetic_data=bundle.synthetic, model_card=card))
        else:
            mv.is_active, mv.model_card = True, card
        n_exp = 0
        for f in sorted(paths.experiments.glob("exp-*.json")):
            rec = json.loads(f.read_text())
            if db.scalar(select(ModelExperiment).where(ModelExperiment.experiment_id == rec["id"])):
                continue
            db.add(ModelExperiment(experiment_id=rec["id"], model_version=rec["model_version"],
                                   dataset_version=rec["dataset_version"], config_hash=rec["config_hash"],
                                   split=rec["split"], results=rec["results"], record=rec,
                                   run_at=datetime.fromisoformat(rec["date"]), tag=rec.get("tag")))
            n_exp += 1
        db.commit()
        print(f"model version {bundle.version} active; {n_exp} new experiment record(s)")


if __name__ == "__main__":
    load()
