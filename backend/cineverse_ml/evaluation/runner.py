"""Reproducible offline experiments (LEARNING_GUIDE chapter N).

Split strategies (both leakage-resistant):
  global_temporal    one cut-off timestamp at the (1 - test_fraction) quantile of the
                     sampled population's ratings.  Everything before trains every model,
                     everything after is test.  No model sees the future.
  per_user_temporal  each user's last test_fraction of ratings (by time) is test.  More
                     users get evaluated, but the training set can contain ratings made
                     *after* another user's test ratings (mild global leakage).

Every model in the comparison is trained from scratch on the same training split and
evaluated on the same users with the same candidate rules (training items excluded).
Remaining known leak: the MovieLens tag genome is a single snapshot computed from all
data, so genome-based content features may encode some post-cut-off information.

Each run writes data/experiments/<id>.json containing model version, dataset version,
the full configuration and its hash, the split, the date and every metric.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from cineverse_ml.config import config_hash, get_paths
from cineverse_ml.data.movielens import current_processed, load_processed
from cineverse_ml.evaluation import metrics as M
from cineverse_ml.models.hybrid import UserProfile
from cineverse_ml.models.knn import UserKNN

ALL_MODELS = ("popularity", "content", "semantic", "item_cf", "user_cf", "als", "hybrid", "ncf")


def split_ratings(ratings: pd.DataFrame, how: str, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if how == "global_temporal":
        cut = int(ratings["timestamp"].quantile(1 - test_fraction))
        train, test = ratings[ratings["timestamp"] < cut], ratings[ratings["timestamp"] >= cut]
        info = {"cutoff_timestamp": cut, "cutoff_date": datetime.fromtimestamp(cut, timezone.utc).date().isoformat()}
    elif how == "per_user_temporal":
        r = ratings.sort_values(["user_id", "timestamp"])
        rank = r.groupby("user_id").cumcount(ascending=False)
        size = r.groupby("user_id")["movie_id"].transform("size")
        is_test = rank < np.maximum(1, (size * test_fraction).astype(int))
        train, test = r[~is_test], r[is_test]
        info = {}
    else:
        raise ValueError(how)
    info.update({"split": how, "test_fraction": test_fraction, "train_ratings": int(len(train)),
                 "test_ratings": int(len(test))})
    return train, test, info


def _top_k(scores: np.ndarray, exclude: np.ndarray, k: int) -> list[int]:
    s = scores.astype(np.float64).copy()
    s[exclude] = -np.inf
    idx = np.argpartition(-s, k)[:k]
    return [int(i) for i in idx[np.argsort(-s[idx])]]


def run_experiment(cfg: dict, models: list[str], tag: str = "", verbose: bool = True) -> dict:
    from cineverse_ml.train import sample_training_users, train  # local import: avoid cycle

    t_start = time.time()
    ev = cfg["evaluation"]
    seed = cfg["random_seed"]
    paths = get_paths()
    pdir = current_processed(paths.processed)
    data = load_processed(pdir)
    ratings = data["ratings"]
    # same reproducible population for every model; experiments use a smaller sample than serving
    exp_cfg = json.loads(json.dumps(cfg))
    exp_cfg.setdefault("training", {})["max_users"] = ev.get("population_users", 20000)
    users = sample_training_users(ratings, exp_cfg, seed)
    pop_ratings = ratings[ratings["user_id"].isin(set(users))]
    train_r, test_r, split_info = split_ratings(pop_ratings, ev["split"], ev["test_fraction"])
    tags = data["tags"]
    if "cutoff_timestamp" in split_info:
        tags = tags[tags["timestamp"] < split_info["cutoff_timestamp"]]
    exp_cfg["training"]["max_users"] = None
    if verbose:
        print(f"split: {split_info}", flush=True)
    bundle = train(cfg=exp_cfg, ratings_override=train_r, tags_override=tags, save=False, verbose=verbose)

    idx = bundle.index_of()
    n = len(idx)
    tr = train_r[train_r["movie_id"].isin(idx.keys())]
    te = test_r[test_r["movie_id"].isin(idx.keys())]
    tr_counts = tr.groupby("user_id").size()
    rel = te[te["rating"] >= ev["relevance_threshold"]].groupby("user_id")["movie_id"].apply(
        lambda s: {idx[int(m)] for m in s})
    eligible = [u for u in rel.index if tr_counts.get(u, 0) >= ev["min_train_ratings"]]
    rng = np.random.default_rng(seed)
    if len(eligible) > ev["max_eval_users"]:
        eligible = sorted(rng.choice(eligible, ev["max_eval_users"], replace=False).tolist())
    user_hist = {u: g for u, g in tr[tr["user_id"].isin(set(eligible))].groupby("user_id")}
    urow = {int(u): i for i, u in enumerate(bundle.training_users)}
    k = ev["k"]
    pop_scores = bundle.popularity.score()
    item_prob = bundle.popularity.interaction_probability()
    emb = bundle.features.semantic

    from cineverse_ml.models.interactions import build_interactions
    inter = build_interactions(tr, idx)
    uknn = UserKNN(cfg["user_knn"]["neighbors"], cfg["user_knn"]["shrinkage"]).fit(inter.R) if "user_cf" in models else None
    ncf = None
    ncf_info = None
    if "ncf" in models:
        from cineverse_ml.models import ncf as ncf_mod
        if ncf_mod.available():
            if verbose:
                print("training NCF ...", flush=True)
            t0 = time.time()
            ncf = ncf_mod.NCFRecommender(cfg["ncf"], seed).fit(
                inter.R, inter.timestamps, paths.artifacts / "ncf" / tag_or_now(tag), verbose=verbose)
            ncf_info = {"history": ncf.history, "best_epoch": ncf.best_epoch, "seconds": round(time.time() - t0, 1)}
        else:
            models = [m for m in models if m != "ncf"]
    rec = bundle.recommender()

    lists = {m: {} for m in models}
    t_models = {m: 0.0 for m in models}
    for u in eligible:
        h = user_hist[u]
        ratings_idx = {idx[int(m)]: float(r) for m, r in zip(h["movie_id"], h["rating"])}
        seen = np.fromiter(ratings_idx.keys(), dtype=np.int64)
        prof = UserProfile(ratings=ratings_idx)
        row = urow.get(int(u))
        for m in models:
            t0 = time.time()
            if m == "popularity":
                out = _top_k(pop_scores, seen, k)
            elif m == "content":
                s, _ = bundle.content.score_profile(ratings_idx, cfg["hybrid"]["like_threshold"])
                out = _top_k(s, seen, k)
            elif m == "semantic":
                liked = [i for i, r in ratings_idx.items() if r >= cfg["hybrid"]["like_threshold"]] or list(ratings_idx)
                centroid = emb[liked].mean(axis=0)
                out = _top_k(emb @ centroid, seen, k)
            elif m == "item_cf":
                s, _ = bundle.item_knn.score_profile(ratings_idx)
                out = _top_k(s, seen, k)
            elif m == "user_cf":
                out = _top_k(uknn.score_profile(ratings_idx, exclude_row=row), seen, k)
            elif m == "als":
                s = bundle.als.score_user_row(row) if row is not None else bundle.als.score_profile(ratings_idx)
                out = _top_k(s, seen, k)
            elif m == "hybrid":
                out = [it["index"] for it in rec.recommend(prof, k, "hybrid", diversify=True, explain=False)["items"]]
            elif m == "hybrid_no_mmr":
                out = [it["index"] for it in rec.recommend(prof, k, "hybrid", diversify=False, explain=False)["items"]]
            elif m == "ncf":
                out = _top_k(ncf.score_user_row(row), seen, k) if row is not None else []
            else:
                raise ValueError(m)
            t_models[m] += time.time() - t0
            lists[m][u] = out

    baseline = {u: _top_k(pop_scores, np.fromiter((idx[int(x)] for x in user_hist[u]["movie_id"]), np.int64), k)
                for u in eligible}
    results = {}
    for m in models:
        P, R_, N, A, D, Nv, S = [], [], [], [], [], [], []
        for u in eligible:
            out, r = lists[m][u], rel[u]
            P.append(M.precision_at_k(out, r, k)); R_.append(M.recall_at_k(out, r, k))
            N.append(M.ndcg_at_k(out, r, k)); A.append(M.average_precision_at_k(out, r, k))
            D.append(M.intra_list_diversity(out, emb)); Nv.append(M.novelty(out, item_prob))
            S.append(M.serendipity(out, r, baseline[u]))
        results[m] = {f"precision@{k}": float(np.mean(P)), f"recall@{k}": float(np.mean(R_)),
                      f"ndcg@{k}": float(np.mean(N)), f"map@{k}": float(np.mean(A)),
                      "catalog_coverage": M.catalog_coverage(list(lists[m].values()), n),
                      "intra_list_diversity": float(np.mean(D)), "novelty_bits": float(np.mean(Nv)),
                      "serendipity": float(np.mean(S)),
                      "ms_per_user": round(1000 * t_models[m] / max(1, len(eligible)), 2)}
        results[m] = {kk: round(v, 5) for kk, v in results[m].items()}

    exp_id = f"exp-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}" + (f"-{tag}" if tag else "")
    record = {
        "id": exp_id, "date": datetime.now(timezone.utc).isoformat(), "tag": tag,
        "dataset_version": data["lineage"]["dataset_version"], "synthetic_data": bool(data["lineage"].get("synthetic")),
        "model_version": bundle.version, "config_hash": config_hash(cfg), "config": cfg,
        "split": split_info, "population_users": int(len(users)), "eval_users": len(eligible),
        "catalog_size": n, "k": k, "relevance_threshold": ev["relevance_threshold"],
        "models": models, "results": results, "ncf_training": ncf_info,
        "environment": {"python": platform.python_version(), "machine": platform.machine()},
        "runtime_seconds": round(time.time() - t_start, 1),
        "limitations": [
            "Offline metrics only measure agreement with what users happened to rate later, not satisfaction.",
            "Unrated items are treated as irrelevant, so precision is a lower bound.",
            "MovieLens users self-select what to rate (popularity bias in the test set favours popular items).",
            "The tag genome is a static snapshot and may leak post-cut-off information into content features.",
        ],
    }
    out = paths.experiments / f"{exp_id}.json"
    out.write_text(json.dumps(record, indent=2, default=str))
    if verbose:
        print(f"saved {out}", flush=True)
    return record


def tag_or_now(tag: str) -> str:
    return tag or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
