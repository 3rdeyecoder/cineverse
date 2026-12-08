"""Offline training: processed dataset -> versioned model bundle (LEARNING_GUIDE chapter P).

    catalogue filter -> features -> interactions -> popularity -> ALS -> item-kNN
    -> DNA (+ classifier) -> content neighbours -> clustering -> collections
    -> quality regression -> bundle.joblib + model_card.json

The API only *loads* bundles; it never trains.  This keeps online latency predictable
and makes every served model reproducible from (dataset_version, config).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict

from cineverse_ml.config import config_hash, get_paths, load_model_config
from cineverse_ml.data.movielens import current_processed, load_processed
from cineverse_ml.dna.clustering import cluster_movies, describe_clusters
from cineverse_ml.dna.collections import build_collections
from cineverse_ml.dna.lexicon import DNA_KEYS
from cineverse_ml.dna.scoring import compute_dna
from cineverse_ml.dna.themes import compute_themes
from cineverse_ml.features.pipeline import build_features
from cineverse_ml.models.als import ImplicitALS
from cineverse_ml.models.content import ContentModel
from cineverse_ml.models.hybrid import HybridRecommender
from cineverse_ml.models.interactions import build_interactions
from cineverse_ml.models.knn import ItemKNN
from cineverse_ml.models.popularity import PopularityModel
from cineverse_ml.models.search import SearchEngine


@dataclass
class ModelBundle:
    version: str
    dataset_version: str
    created_at: str
    config: dict
    synthetic: bool
    catalog: pd.DataFrame                # one row per modelled movie, aligned with every index
    features: object
    popularity: PopularityModel
    als: ImplicitALS
    item_knn: ItemKNN
    content: ContentModel
    dna: object
    clusters: dict
    cluster_descriptions: list[dict]
    collections: list[dict]
    quality_card: dict
    model_card: dict
    themes: object = None
    formats: dict = None
    training_users: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _recommender: object = None
    _search: object = None

    # convenience -------------------------------------------------------------
    # Derived lookups are built once and cached: they are read inside per-request loops, and
    # rebuilding a 23k-element list on every access made /recommendations/onboarding take ~40 s.
    @property
    def titles(self) -> list[str]:
        if getattr(self, "_titles", None) is None:
            self._titles = self.catalog["title"].tolist()
        return self._titles

    @property
    def genre_sets(self) -> list[set[str]]:
        if getattr(self, "_genre_sets", None) is None:
            self._genre_sets = [set(g) for g in self.catalog["genres"]]
        return self._genre_sets

    def index_of(self) -> dict[int, int]:
        if getattr(self, "_index", None) is None:
            self._index = {int(m): i for i, m in enumerate(self.catalog["movie_id"])}
        return self._index

    def recommender(self) -> HybridRecommender:
        if self._recommender is None:
            self._recommender = HybridRecommender(
                self.content, self.item_knn, self.als, self.catalog["bayes_rating"].to_numpy(),
                self.catalog["rating_count"].to_numpy(), self.genre_sets, self.titles, self.config,
                self.features.semantic,
                content_only=self.catalog["content_only"].to_numpy() if "content_only" in self.catalog else None,
                tmdb_votes=pd.to_numeric(self.catalog.get("tmdb_vote_count"), errors="coerce").to_numpy()
                if "tmdb_vote_count" in self.catalog else None,
                formats=getattr(self, "formats", None))
        return self._recommender

    def search_engine(self) -> SearchEngine:
        if self._search is None:
            c = self.catalog
            self._search = SearchEngine(
                self.features, self.content, self.dna.scores, self.dna.provenance, c["bayes_rating"].to_numpy(),
                c["rating_count"].to_numpy(), c["year"].astype("float").to_numpy(),
                pd.to_numeric(c["runtime"], errors="coerce").to_numpy(dtype=float), self.titles, self.genre_sets,
                self.config, themes=getattr(self, "themes", None),
                content_only=self.catalog["content_only"].to_numpy() if "content_only" in self.catalog else None,
                formats=getattr(self, "formats", None))
        return self._search

    def __getstate__(self):
        state = dict(self.__dict__)
        for k in ("_recommender", "_search", "_titles", "_genre_sets", "_index"):
            state[k] = None
        return state


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def sample_training_users(ratings: pd.DataFrame, cfg: dict, seed: int) -> np.ndarray:
    tr = cfg.get("training", {})
    counts = ratings.groupby("user_id").size()
    eligible = counts[counts >= tr.get("min_user_ratings", 1)].index.to_numpy()
    mx = tr.get("max_users")
    if mx and len(eligible) > mx:
        eligible = np.sort(np.random.default_rng(seed).choice(eligible, size=mx, replace=False))
    return eligible


_NAME_COLON = re.compile(r"^[A-Z][\w.'\-]*\.?( [A-Z][\w.'\-]*\.?){0,3}:\s")


def standup_format(catalog: pd.DataFrame, themes) -> tuple[np.ndarray, dict]:
    """Stand-up special detector: 1.0 = confirmed, 0.5 = likely, 0 = no.

    confirmed: viewer tags / tag genome / TMDB keywords say stand-up (theme evidence >= 0.35), or the title looks
               like "Comedian Name: Special", Comedy is the only genre and the runtime is <= 85 minutes.
    likely:    the title/genre pattern matches but the runtime is unknown (no TMDB metadata).
    A learned classifier was evaluated and rejected: at any threshold its cross-validated precision stayed below
    70 % (it flagged Friday and Ace Ventura - it learned "comedy audience", not "stand-up")."""
    n = len(catalog)
    out = np.zeros(n, np.float32)
    j = themes.keys.index("standup") if themes is not None and "standup" in themes.keys else None
    observed = (themes.scores[:, j] >= 0.35) & (themes.provenance[:, j] == 2) if j is not None else np.zeros(n, bool)
    titled = np.array([bool(_NAME_COLON.match(str(t))) and list(g) == ["Comedy"]
                       for t, g in zip(catalog["title"], catalog["genres"])])
    rt = pd.to_numeric(catalog.get("runtime"), errors="coerce").to_numpy(dtype=float) if "runtime" in catalog \
        else np.full(n, np.nan)
    out[titled & np.isnan(rt)] = 0.5
    out[titled & (rt <= 85)] = 1.0
    out[observed] = 1.0
    return out, {"confirmed": int((out == 1).sum()), "likely": int((out == 0.5).sum()),
                 "rule": "theme evidence, or 'Name: Title' + Comedy-only + runtime <= 85 min (likely if runtime unknown)"}


def calibrate_tmdb_quality(catalog: pd.DataFrame, min_r: int, m_tmdb: float = 200.0) -> tuple[pd.DataFrame, dict]:
    """Give content-only films (too few MovieLens ratings) a quality score on the MovieLens scale.

    1. Shrink each TMDB vote average toward the TMDB mean (Bayesian, prior strength m_tmdb votes).
    2. Fit a linear map  bayes_movielens ~ a + b * tmdb_shrunk  on films that have plenty of both
       (ordinary least squares; recorded in the model card with its correlation).
    3. Apply it to content-only films.  `quality_source` says which scale each score came from."""
    catalog = catalog.copy()
    catalog["quality_source"] = "movielens"
    va = pd.to_numeric(catalog.get("tmdb_vote_average"), errors="coerce") if "tmdb_vote_average" in catalog else \
        pd.Series(np.nan, index=catalog.index)
    vc = pd.to_numeric(catalog.get("tmdb_vote_count"), errors="coerce") if "tmdb_vote_count" in catalog else \
        pd.Series(np.nan, index=catalog.index)
    has = va.notna() & vc.notna() & (vc > 0)
    info: dict = {"films_with_tmdb_votes": int(has.sum())}
    co = catalog["content_only"].to_numpy()
    if not has.any():
        catalog.loc[co, "quality_source"] = "none"
        return catalog, info
    C = float(np.average(va[has], weights=vc[has]))
    shrunk = (vc / (vc + m_tmdb)) * va + (m_tmdb / (vc + m_tmdb)) * C
    fit = has & (catalog["rating_count"] >= 100) & (vc >= 100)
    if fit.sum() >= 50:
        b, a = np.polyfit(shrunk[fit], catalog.loc[fit, "bayes_rating"], 1)
        r = float(np.corrcoef(shrunk[fit], catalog.loc[fit, "bayes_rating"])[0, 1])
        info.update({"method": "ols bayes_movielens ~ tmdb_shrunk", "intercept": round(float(a), 4),
                     "slope": round(float(b), 4), "pearson_r": round(r, 4), "n": int(fit.sum())})
    else:
        a, b = 0.0, 0.5
        info.update({"method": "fallback: tmdb/2 (fewer than 50 films with both scales)"})
    target = co & has.to_numpy()
    catalog.loc[target, "bayes_rating"] = np.clip(a + b * shrunk[target], 0.5, 5.0)
    catalog.loc[target, "quality_source"] = "tmdb"
    catalog.loc[co & ~has.to_numpy(), "quality_source"] = "none"
    info.update({"tmdb_prior_mean": round(C, 3), "tmdb_prior_votes": m_tmdb, "applied_to": int(target.sum())})
    return catalog, info


def recent_collection(catalog: pd.DataFrame, limit: int = 60) -> dict:
    idx = np.where(catalog["content_only"].to_numpy() & (catalog["quality_source"] == "tmdb").to_numpy())[0]
    vc = pd.to_numeric(catalog["tmdb_vote_count"], errors="coerce").fillna(0).to_numpy()
    score = catalog["bayes_rating"].to_numpy() + 0.15 * np.log10(1 + vc)
    order = idx[np.argsort(-score[idx])][:limit]
    return dict(slug="recent-releases", title="New Since MovieLens",
                tagline="Well-reviewed films released after the MovieLens data was collected.",
                rule="Films added from TMDB (no MovieLens ratings yet), ranked by their TMDB audience score "
                     "calibrated to the MovieLens scale, with a small boost for vote count.",
                items=[int(i) for i in order])


def quality_regression(X: np.ndarray, y: np.ndarray, mask: np.ndarray, seed: int) -> tuple[Ridge, dict]:
    """Ridge regression predicting a movie's Bayesian rating from content features.
    Purpose: a quality prior for newly added movies that have no ratings yet."""
    model = Ridge(alpha=10.0)
    pred = cross_val_predict(model, X[mask], y[mask], cv=KFold(5, shuffle=True, random_state=seed))
    rmse = float(np.sqrt(np.mean((pred - y[mask]) ** 2)))
    base = float(np.sqrt(np.mean((y[mask].mean() - y[mask]) ** 2)))
    r2 = 1 - rmse ** 2 / base ** 2
    model.fit(X[mask], y[mask])
    return model, {"model": "ridge(alpha=10)", "target": "bayes_rating", "cv_rmse": round(rmse, 4),
                   "baseline_rmse_predict_mean": round(base, 4), "cv_r2": round(r2, 4), "n": int(mask.sum())}


def train(processed_dir: Path | None = None, cfg: dict | None = None, out_root: Path | None = None,
          ratings_override: pd.DataFrame | None = None, tags_override: pd.DataFrame | None = None,
          save: bool = True, verbose: bool = True) -> ModelBundle:
    t0 = time.time()
    log = (lambda m: _log(m, t0)) if verbose else (lambda m: None)
    cfg = cfg or load_model_config()
    seed = cfg["random_seed"]
    paths = get_paths()
    processed_dir = processed_dir or current_processed(paths.processed)
    data = load_processed(processed_dir)
    ratings = ratings_override if ratings_override is not None else data["ratings"]
    tags = tags_override if tags_override is not None else data["tags"]

    min_r = cfg.get("catalog", {}).get("min_ratings", 1)
    counts = ratings.groupby("movie_id").size()
    keep_ids = set(counts[counts >= min_r].index)
    rated_ids = set(keep_ids)                     # films with enough ratings for collaborative models
    if "force_include" in data["movies"].columns:  # recent releases from TMDB (content-only)
        keep_ids |= set(data["movies"].loc[data["movies"]["force_include"].fillna(False).astype(bool), "movie_id"])
    catalog = data["movies"][data["movies"]["movie_id"].isin(keep_ids)].reset_index(drop=True)
    # recompute rating statistics on exactly the ratings this model sees (matters for evaluation splits)
    from cineverse_ml.data.movielens import rating_statistics
    catalog = catalog.drop(columns=[c for c in ("rating_count", "rating_mean", "rating_std", "bayes_rating",
                                                "popularity_pct") if c in catalog.columns])
    catalog, rstats = rating_statistics(catalog, ratings[ratings["movie_id"].isin(keep_ids)],
                                        cfg["popularity"]["min_votes_quantile"], cfg["popularity"]["min_votes_floor"])
    catalog["content_only"] = ~catalog["movie_id"].isin(rated_ids)
    catalog, calib = calibrate_tmdb_quality(catalog, min_r)
    if "catalog_source" not in catalog.columns:
        catalog["catalog_source"] = "movielens"
    log(f"catalogue: {len(catalog)} movies ({int((~catalog['content_only']).sum())} with >= {min_r} ratings, "
        f"{int(catalog['content_only'].sum())} content-only recent releases) of {len(data['movies'])}")

    features = build_features(catalog, tags, cfg, data.get("genome_scores"), data.get("genome_tags"))
    item_index = features.index_of()
    log(f"features: genre {features.genre.shape}, tags {features.tags.shape}, semantic {features.semantic.shape}, "
        f"genome {'yes' if features.genome is not None and features.genome.shape[1] > 1 else 'no'}")

    users = sample_training_users(ratings[ratings["movie_id"].isin(rated_ids)], cfg, seed)
    tr = ratings[ratings["user_id"].isin(set(users)) & ratings["movie_id"].isin(rated_ids)]
    inter = build_interactions(tr, item_index)
    log(f"interactions: {inter.n_users} users x {inter.n_items} items, nnz={inter.R.nnz}")

    pop = PopularityModel(cfg["popularity"]["min_votes_quantile"], cfg["popularity"]["min_votes_floor"]).fit(inter.R)
    a = cfg["als"]
    als = ImplicitALS(a["factors"], a["regularization"], a["alpha"], a["rating_offset"], a["iterations"], seed)
    als.fit(inter.R)
    log(f"ALS: loss {als.loss_history[0]:.0f} -> {als.loss_history[-1]:.0f}")
    k = cfg["item_knn"]
    iknn = ItemKNN(k["neighbors"], k["shrinkage"], k["min_common_users"]).fit(inter.R)
    log(f"item-kNN: {iknn.S.nnz} similarity entries")

    genre_dense = features.genre.toarray()
    clf_X = np.hstack([genre_dense, als.Y, features.numeric[:, :2]] +
                      ([features.semantic] if features.available["plot"].mean() > 0.3 else []))
    gen_raw = None
    if data.get("genome_scores") is not None:
        from cineverse_ml.features.pipeline import genome_matrix
        gen_raw, gnames = genome_matrix(catalog, data["genome_scores"], data["genome_tags"])
    dna = compute_dna(features.tag_lists, clf_X, cfg, seed, gen_raw, gnames if gen_raw is not None else None)
    log(f"DNA: {dna.model_card.get('observed_source')}; " + ", ".join(
        f"{kk}:{v.get('cv_roc_auc', '-')}" for kk, v in dna.model_card["dimensions"].items()))

    content_only = catalog["content_only"].to_numpy()
    if content_only.any():
        # Content-only films have no ratings, so their ALS factors are meaningless and the DNA classifier would be
        # extrapolating far outside its training data: keep only observed evidence (TMDB keywords) for them.
        est = dna.provenance == 1
        drop = est & content_only[:, None]
        dna.scores[drop] = 0.0
        dna.provenance[drop] = 0
    themes = compute_themes(features.tag_lists, clf_X, gen_raw, gnames if gen_raw is not None else None, seed)
    standup, standup_info = standup_format(catalog, themes)
    log(f"stand-up specials: {standup_info['confirmed']} confirmed, {standup_info['likely']} likely")
    log("themes: " + ", ".join(f"{k}:{v.get('cv_roc_auc', 'obs')}" for k, v in themes.model_card["themes"].items()))

    cs = cfg["content_similarity"]
    content = ContentModel(features, dna.scores, cs["weights"]).fit_neighbors(cs["top_k_neighbors"], cs["block_size"])
    log("content neighbours computed")

    bayes = catalog["bayes_rating"].to_numpy()
    cnt = catalog["rating_count"].to_numpy()
    rows = np.where((cnt >= cfg["clustering"]["min_ratings_for_clustering"]) & ~catalog["content_only"].to_numpy())[0]
    clusters = cluster_movies(rows, genre_dense, dna.scores, features.semantic, als.Y, cfg["clustering"], seed)
    cluster_of = np.full(len(catalog), -1)
    cluster_of[clusters["rows"]] = clusters["labels"]
    clusters["cluster_of"] = cluster_of
    descriptions = describe_clusters(clusters, genre_dense, features.genre_names, dna.scores, features.tag_lists,
                                     features.movie_ids.tolist(), bayes)
    log(f"clustering: k={clusters['k']} {clusters['comparison']['kmeans']}")

    collections = build_collections([set(g) for g in catalog["genres"]], dna.scores, dna.provenance, bayes, cnt,
                                    cluster_of, rstats["prior_votes_m"])
    collections.append(recent_collection(catalog))
    q_model, q_card = quality_regression(np.hstack([genre_dense, dna.scores, features.numeric[:, :4]]), bayes,
                                         cnt >= rstats["prior_votes_m"], seed)
    q_card["coefficients_top"] = sorted(
        zip(features.genre_names + [f"dna:{d}" for d in DNA_KEYS] + features.numeric_names[:4],
            np.round(q_model.coef_, 4).tolist()), key=lambda x: -abs(x[1]))[:10]
    log(f"quality regression: {q_card['cv_rmse']} vs baseline {q_card['baseline_rmse_predict_mean']}")

    ds_version = data["lineage"]["dataset_version"]
    version = f"{cfg['model_version_prefix']}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{config_hash(cfg)}"
    model_card = {
        "model_version": version, "dataset_version": ds_version, "config_hash": config_hash(cfg),
        "synthetic_data": bool(data["lineage"].get("synthetic")),
        "catalog_size": int(len(catalog)), "training_users": int(inter.n_users), "training_ratings": int(inter.R.nnz),
        "rating_stats": rstats, "als_loss_history": [round(x, 1) for x in als.loss_history],
        "embedding_backend": getattr(features.embedder, "name", "unknown"),
        "lsa_explained_variance": round(getattr(features.embedder, "explained_variance", 0.0), 4),
        "feature_availability": {kk: round(float(v.mean()), 4) for kk, v in features.available.items()},
        "numeric_feature_stats": features.numeric_stats,
        "content_only_films": int(content_only.sum()), "standup_detection": standup_info, "tmdb_quality_calibration": calib,
        "dna": dna.model_card, "themes": themes.model_card, "quality_regression": q_card,
        "clustering": {kk: clusters[kk] for kk in ("k", "sweep", "comparison", "pca_explained_variance",
                                                   "pca_total_variance", "input_dims")},
        "training_seconds": round(time.time() - t0, 1),
    }
    bundle = ModelBundle(version=version, dataset_version=ds_version, created_at=datetime.now(timezone.utc).isoformat(),
                         config=cfg, synthetic=bool(data["lineage"].get("synthetic")), catalog=catalog,
                         features=features, popularity=pop, als=als, item_knn=iknn, content=content, dna=dna,
                         clusters=clusters, cluster_descriptions=descriptions, collections=collections,
                         quality_card=q_card, model_card=model_card, themes=themes, training_users=inter.user_ids,
                         formats={"standup": standup})
    bundle.quality_model = q_model  # type: ignore[attr-defined]
    if save:
        out = (out_root or paths.artifacts) / version
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, out / "bundle.joblib", compress=3)
        (out / "model_card.json").write_text(json.dumps(model_card, indent=2, default=str))
        ((out_root or paths.artifacts) / "CURRENT").write_text(version)
        log(f"saved {out}")
    return bundle


def load_bundle(path: Path | None = None) -> ModelBundle:
    paths = get_paths()
    if path is None:
        marker = paths.artifacts / "CURRENT"
        if not marker.exists():
            raise FileNotFoundError("No trained model. Run: python -m cineverse_ml.cli train")
        path = paths.artifacts / marker.read_text().strip()
    return joblib.load(Path(path) / "bundle.joblib")


ONLINE_SECTIONS = ("search", "hybrid")


def apply_online_config(bundle: ModelBundle, cfg: dict) -> ModelBundle:
    """Ranking weights used at request time (search, hybrid) can change without retraining;
    everything learned offline stays as trained.  The bundle records both."""
    for sec in ONLINE_SECTIONS:
        if sec in cfg:
            bundle.config[sec] = cfg[sec]
    bundle._recommender = None
    bundle._search = None
    return bundle
