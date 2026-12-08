"""Offline top-K recommendation metrics (LEARNING_GUIDE chapter N).

All accuracy metrics treat a test item as *relevant* when the user rated it >= threshold
after the split point.  `recs` is the ordered list of recommended item indices.

precision@K = |recs ∩ rel| / K
recall@K    = |recs ∩ rel| / |rel|
DCG@K       = sum_{p=1..K} rel_p / log2(p + 1);  NDCG = DCG / ideal DCG
AP@K        = (1 / min(|rel|, K)) * sum_{p: recs_p in rel} precision@p
coverage    = |union of all users' recs| / |catalogue|
ILD         = mean pairwise (1 - cosine) between items in one list (intra-list diversity)
novelty     = mean -log2 p(i), p(i) = share of training interactions on item i
serendipity = share of recs that are relevant AND absent from the popularity baseline's
              list for the same user (Ge, Delgado-Battenfeld & Jannach 2010)
"""
from __future__ import annotations

import numpy as np


def precision_at_k(recs: list[int], rel: set[int], k: int) -> float:
    return len(set(recs[:k]) & rel) / k if k else 0.0


def recall_at_k(recs: list[int], rel: set[int], k: int) -> float:
    return len(set(recs[:k]) & rel) / len(rel) if rel else 0.0


def ndcg_at_k(recs: list[int], rel: set[int], k: int) -> float:
    dcg = sum(1.0 / np.log2(p + 2) for p, i in enumerate(recs[:k]) if i in rel)
    ideal = sum(1.0 / np.log2(p + 2) for p in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def average_precision_at_k(recs: list[int], rel: set[int], k: int) -> float:
    hits, total = 0, 0.0
    for p, i in enumerate(recs[:k], start=1):
        if i in rel:
            hits += 1
            total += hits / p
    return total / min(len(rel), k) if rel else 0.0


def intra_list_diversity(recs: list[int], emb: np.ndarray) -> float:
    if len(recs) < 2:
        return 0.0
    E = emb[recs]
    S = E @ E.T
    n = len(recs)
    return float(1 - (S.sum() - np.trace(S)) / (n * (n - 1)))


def novelty(recs: list[int], item_prob: np.ndarray) -> float:
    return float(np.mean(-np.log2(item_prob[recs]))) if recs else 0.0


def serendipity(recs: list[int], rel: set[int], baseline: list[int]) -> float:
    if not recs:
        return 0.0
    b = set(baseline)
    return sum(1 for i in recs if i in rel and i not in b) / len(recs)


def catalog_coverage(all_recs: list[list[int]], n_items: int) -> float:
    return len({i for r in all_recs for i in r}) / n_items if n_items else 0.0
