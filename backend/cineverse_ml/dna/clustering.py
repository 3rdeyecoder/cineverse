"""Unsupervised discovery of movie groups (LEARNING_GUIDE chapters K and L).

Input matrix (one row per movie with enough ratings to have stable features):
    [ genre multi-hot | DNA scores | semantic embedding | ALS item factors ], each block
    standardised and scaled by 1/sqrt(block width) so no block dominates by size.
PCA reduces it to `pca_components` dimensions (denoising + speed); the first two
components also give the 2-D "map" drawn in the UI.

K-means is run for k in [k_min, k_max]; k is chosen by the best silhouette score.
Agglomerative (Ward) clustering is run at the same k for comparison.  Both are scored with
silhouette (higher is better, range -1..1) and Davies-Bouldin (lower is better).

Cluster *descriptions* are generated from their contents: genres and tags that are
over-represented relative to the whole catalogue (lift), plus exemplar movies closest to
the centroid.  They are descriptions, not ground-truth genres.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from cineverse_ml.dna.lexicon import DNA_BY_KEY, DNA_KEYS


def _block(X: np.ndarray) -> np.ndarray:
    X = StandardScaler().fit_transform(X)
    return X / np.sqrt(max(1, X.shape[1]))


def cluster_movies(rows: np.ndarray, genre: np.ndarray, dna: np.ndarray, semantic: np.ndarray,
                   item_factors: np.ndarray, cfg: dict, seed: int) -> dict:
    blocks = [genre[rows], dna[rows], semantic[rows]]
    if item_factors is not None:
        blocks.append(item_factors[rows])
    X = np.hstack([_block(b) for b in blocks if b.shape[1] > 0])
    n_comp = int(min(cfg["pca_components"], X.shape[1], len(rows) - 1))
    pca = PCA(n_components=n_comp, random_state=seed)
    Z = pca.fit_transform(X)

    sample = np.random.default_rng(seed).choice(len(Z), size=min(len(Z), 4000), replace=False)
    sweep = []
    best = None
    for k in range(cfg["k_min"], min(cfg["k_max"], len(rows) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        sil = float(silhouette_score(Z[sample], km.labels_[sample]))
        dbi = float(davies_bouldin_score(Z, km.labels_))
        sweep.append({"k": k, "silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4),
                      "inertia": round(float(km.inertia_), 2)})
        if best is None or sil > best[0]:
            best = (sil, k, km)
    _, k, km = best
    # Ward linkage is O(n^2) in memory, so it is compared on the same reproducible sample (<= 4,000 movies)
    # used for the silhouette estimate.
    agg_idx = sample if len(Z) > 5000 else np.arange(len(Z))
    agg_idx = agg_idx[:5000]
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z[agg_idx])
    comparison = {
        "kmeans": {"k": k, "silhouette": round(float(silhouette_score(Z[sample], km.labels_[sample])), 4),
                   "davies_bouldin": round(float(davies_bouldin_score(Z, km.labels_)), 4),
                   "sizes": np.bincount(km.labels_).tolist()},
    }
    comparison["hierarchical_ward"] = {
        "k": k, "evaluated_on": int(len(agg_idx)),
        "silhouette": round(float(silhouette_score(Z[agg_idx], agg.labels_)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(Z[agg_idx], agg.labels_)), 4),
        "sizes": np.bincount(agg.labels_).tolist()}
    comparison["kmeans_on_same_sample"] = {
        "silhouette": round(float(silhouette_score(Z[agg_idx], km.labels_[agg_idx])), 4),
        "davies_bouldin": round(float(davies_bouldin_score(Z[agg_idx], km.labels_[agg_idx])), 4)}
    return {"rows": rows, "labels": km.labels_.astype(np.int16), "coords": Z[:, :2].astype(np.float32),
            "centroid_dist": np.linalg.norm(Z - km.cluster_centers_[km.labels_], axis=1).astype(np.float32),
            "k": k, "sweep": sweep, "comparison": comparison,
            "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_[:10]],
            "pca_total_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
            "input_dims": int(X.shape[1])}


def describe_clusters(result: dict, genre: np.ndarray, genre_names: list[str], dna: np.ndarray,
                      tag_lists: list[list[str]], titles: list[str], bayes: np.ndarray) -> list[dict]:
    rows, labels = result["rows"], result["labels"]
    g_all = genre[rows].mean(axis=0) + 1e-6
    d_all = dna[rows].mean(axis=0)
    tag_total: dict[str, int] = {}
    for r in rows:
        for t in set(tag_lists[r]):
            tag_total[t] = tag_total.get(t, 0) + 1
    out = []
    for c in range(result["k"]):
        members = rows[labels == c]
        if len(members) == 0:
            continue
        g = genre[members].mean(axis=0)
        lift = g / g_all
        top_g = [genre_names[j] for j in np.argsort(-lift) if g[j] >= 0.25 and lift[j] > 1.2][:3]
        d = dna[members].mean(axis=0)
        top_d = [DNA_BY_KEY[DNA_KEYS[j]].label for j in np.argsort(-(d - d_all)) if d[j] - d_all[j] > 0.05][:3]
        tag_c: dict[str, int] = {}
        for r in members:
            for t in set(tag_lists[r]):
                tag_c[t] = tag_c.get(t, 0) + 1
        n_all = len(rows)
        tag_lift = sorted(((t, (cnt / len(members)) / (tag_total[t] / n_all)) for t, cnt in tag_c.items()
                           if cnt >= 3), key=lambda x: -x[1])[:6]
        mask = labels == c
        order = np.argsort(result["centroid_dist"][mask])
        exemplars = [int(members[i]) for i in order[:6]]
        name_parts = top_d[:2] + top_g[:1]
        out.append({
            "id": int(c),
            "size": int(len(members)),
            "label": " · ".join(name_parts) if name_parts else f"Group {c + 1}",
            "label_method": "auto-generated from over-represented DNA traits and genres (lift vs. catalogue)",
            "top_genres": top_g,
            "top_dna": top_d,
            "distinctive_tags": [t for t, _ in tag_lift],
            "exemplars": exemplars,
            "mean_bayes_rating": round(float(bayes[members].mean()), 3),
            "dna_profile": {k: round(float(d[j]), 3) for j, k in enumerate(DNA_KEYS)},
        })
    return out
