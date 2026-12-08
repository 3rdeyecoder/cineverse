"""Movie DNA: relationship graph, clusters, 2-D map, dimension model cards, insights, research."""
from __future__ import annotations

from collections import deque

import numpy as np
from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from app.api.deps import DB, CurrentUser, Models
from app.db.models import ModelExperiment
from app.services.catalog import cards_for_indices
from app.services.insights import build_insights
from cineverse_ml.dna.lexicon import DNA_DIMENSIONS

router = APIRouter(tags=["movie-dna"])


def _node(m, i: int) -> dict:
    b = m.bundle
    c = b.catalog
    return {"id": m.movie_id(i), "title": c["title"].iat[i],
            "year": int(c["year"].iat[i]) if c["year"].iat[i] is not None and c["year"].iat[i] == c["year"].iat[i] else None,
            "genres": list(c["genres"].iat[i]), "cluster": int(b.clusters["cluster_of"][i]),
            "rating_count": int(c["rating_count"].iat[i]), "bayes_rating": round(float(c["bayes_rating"].iat[i]), 3),
            "top_traits": m.top_traits(i)}


@router.get("/dna/graph")
def graph(m: Models, center: int | None = None, genre: str | None = None,
          decade: int | None = Query(None, ge=1880, le=2030), threshold: float = Query(0.35, ge=0, le=1),
          limit: int = Query(120, ge=10, le=400), depth: int = Query(2, ge=1, le=3)):
    b = m.bundle
    cat = b.catalog
    years = cat["year"].astype("float").to_numpy()
    ok = np.ones(len(cat), bool)
    if genre:
        ok &= np.array([genre in g for g in b.genre_sets])
    if decade:
        ok &= (years >= decade) & (years < decade + 10)
    nb, sc = b.content.neighbors, b.content.neighbor_scores
    nodes: list[int] = []
    if center is not None:
        c = m.idx(center)
        if c is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie is not in the modelled catalogue")
        seen, q = {c}, deque([(c, 0)])
        nodes.append(c)
        while q and len(nodes) < limit:
            i, d = q.popleft()
            if d >= depth:
                continue
            per = 10 if d == 0 else 5
            for j, s in zip(nb[i][:per].tolist(), sc[i][:per].tolist()):
                if s < threshold or j in seen or not ok[j]:
                    continue
                seen.add(j)
                nodes.append(j)
                q.append((j, d + 1))
                if len(nodes) >= limit:
                    break
    else:
        cand = np.where(ok)[0]
        nodes = cand[np.argsort(-cat["rating_count"].to_numpy()[cand])][:limit].tolist()
    node_set = set(nodes)
    edges, seen_pairs = [], set()
    for i in nodes:
        for j, s in zip(nb[i].tolist(), sc[i].tolist()):
            if j in node_set and s >= threshold:
                key = (min(i, j), max(i, j))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    edges.append({"source": m.movie_id(i), "target": m.movie_id(j), "similarity": round(float(s), 4)})
    labels = {d["id"]: d["label"] for d in b.cluster_descriptions}
    return {"nodes": [_node(m, i) for i in nodes], "edges": edges, "center": center, "threshold": threshold,
            "clusters": labels,
            "similarity_scale": {"p50": float(np.percentile(sc[:, 0], 50)), "p90": float(np.percentile(sc[:, 0], 90))}}


@router.get("/dna/dimensions")
def dimensions(m: Models):
    card = m.bundle.dna.model_card
    gt = card.get("genome_tags_per_dimension", {})
    return {"source": card.get("observed_source"), "classifier_labels": card.get("classifier_labels"),
            "movies_with_genome": card.get("movies_with_genome"), "movies_total": card.get("movies_total"),
            "dimensions": [{"key": d.key, "label": d.label, "description": d.description,
                            "evidence_terms": gt.get(d.key) or list(d.tag_terms)[:12],
                            "classifier": card["dimensions"].get(d.key)} for d in DNA_DIMENSIONS]}


@router.get("/dna/clusters")
def clusters(db: DB, m: Models):
    b = m.bundle
    desc = b.cluster_descriptions
    ex_cards = {c["id"]: c for c in cards_for_indices(db, [i for d in desc for i in d["exemplars"][:4]])}
    out = []
    for d in sorted(desc, key=lambda x: -x["size"]):
        out.append({**{k: v for k, v in d.items() if k != "exemplars"},
                    "exemplars": [ex_cards[m.movie_id(i)] for i in d["exemplars"][:4] if m.movie_id(i) in ex_cards]})
    mc = b.model_card["clustering"]
    return {"clusters": out, "metrics": mc, "caution": "Clusters are discovered automatically from genres, DNA, "
            "text embeddings and collaborative factors. Labels are generated from what is over-represented in each "
            "group; they are descriptions, not official genres."}


@router.get("/dna/clusters/{cluster_id}")
def cluster(cluster_id: int, db: DB, m: Models, page: int = Query(1, ge=1), page_size: int = Query(24, ge=1, le=60)):
    b = m.bundle
    d = next((x for x in b.cluster_descriptions if x["id"] == cluster_id), None)
    if d is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Cluster not found")
    members = np.where(b.clusters["cluster_of"] == cluster_id)[0]
    members = members[np.argsort(-b.catalog["rating_count"].to_numpy()[members])]
    chunk = members[(page - 1) * page_size: page * page_size].tolist()
    return {**{k: v for k, v in d.items() if k != "exemplars"}, "page": page, "page_size": page_size,
            "total": int(len(members)), "items": cards_for_indices(db, chunk)}


@router.get("/dna/map")
def dna_map(m: Models, points: int = Query(2500, ge=100, le=6000)):
    """2-D PCA projection of the clustering space (most-rated movies first)."""
    b = m.bundle
    rows, coords, labels = b.clusters["rows"], b.clusters["coords"], b.clusters["labels"]
    order = np.argsort(-b.catalog["rating_count"].to_numpy()[rows])[:points]
    return {"axes": ["PC1", "PC2"], "explained_variance": b.model_card["clustering"]["pca_explained_variance"][:2],
            "points": [{"id": m.movie_id(int(rows[k])), "x": round(float(coords[k, 0]), 3),
                        "y": round(float(coords[k, 1]), 3), "cluster": int(labels[k]),
                        "title": b.titles[int(rows[k])]} for k in order]}


@router.get("/insights/me")
def insights(user: CurrentUser, db: DB):
    return build_insights(db, user.id)


@router.get("/research/experiments")
def experiments(db: DB, limit: int = Query(20, ge=1, le=100)):
    rows = db.scalars(select(ModelExperiment).order_by(ModelExperiment.run_at.desc()).limit(limit)).all()
    out = []
    for r in rows:
        rec = r.record
        out.append({"id": r.experiment_id, "run_at": r.run_at.isoformat(), "tag": r.tag,
                    "model_version": r.model_version, "dataset_version": r.dataset_version,
                    "config_hash": r.config_hash, "split": r.split, "results": r.results,
                    "k": rec.get("k"), "eval_users": rec.get("eval_users"), "population_users": rec.get("population_users"),
                    "catalog_size": rec.get("catalog_size"), "ncf_training": rec.get("ncf_training"),
                    "limitations": rec.get("limitations", []), "synthetic_data": rec.get("synthetic_data", False),
                    "runtime_seconds": rec.get("runtime_seconds")})
    return out


@router.get("/research/model-card")
def model_card(m: Models):
    return m.bundle.model_card
