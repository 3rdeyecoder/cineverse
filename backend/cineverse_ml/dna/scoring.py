"""Movie DNA scores (LEARNING_GUIDE chapters G, O).

Step 1 - observed evidence.  For each movie, count community-tag applications that
match each dimension's vocabulary (lexicon.py).  share_d = hits_d / total_tag_apps.

Step 2 - estimates for movies without tags.  Most MovieLens movies have no tags, so for
each dimension we train a logistic-regression *classifier*:
    label = 1 if the movie has tag evidence for the dimension (share >= 0.15)
    label = 0 if it has >= min_tag_evidence tags but none for the dimension
    features = genres + collaborative item factors (ALS) + plot embedding + year
Quality is measured with 5-fold stratified cross-validated ROC-AUC and stored in the
artifact; the UI's model card shows it.  A dimension with too few positive examples is
not estimated at all (rather than guessing).

Step 3 - combine.  score = w * observed + (1 - w) * estimate, w = n_tags / (n_tags + 3).
Every score carries its provenance ("observed", "estimated" or "none") so explanations
can say "viewers tagged it ..." vs "estimated from similar movies".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from cineverse_ml.dna.lexicon import DNA_KEYS, tag_dimension_hits

POSITIVE_SHARE = 0.15


@dataclass
class DnaResult:
    scores: np.ndarray        # n x D in [0, 1]
    observed: np.ndarray      # n x D observed share (nan when no tags)
    estimated: np.ndarray     # n x D classifier probability (nan when dimension not modelled)
    evidence: np.ndarray      # n tag applications per movie
    provenance: np.ndarray    # n x D: 2 observed (>=3 tags), 1 estimated, 0 none
    top_tags: list[list[tuple[str, int]]]
    model_card: dict


def observed_dna(tag_lists: list[list[str]]) -> tuple[np.ndarray, np.ndarray, list[list[tuple[str, int]]]]:
    n, D = len(tag_lists), len(DNA_KEYS)
    share = np.full((n, D), np.nan)
    evidence = np.zeros(n, dtype=int)
    top = []
    kidx = {k: j for j, k in enumerate(DNA_KEYS)}
    for i, tags in enumerate(tag_lists):
        evidence[i] = len(tags)
        counts: dict[str, int] = {}
        for t in tags:
            counts[t] = counts.get(t, 0) + 1
        top.append(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12])
        if not tags:
            continue
        hits = np.zeros(D)
        for t, c in counts.items():
            for k in tag_dimension_hits(t):
                hits[kidx[k]] += c
        share[i] = hits / len(tags)
    return share, evidence, top


def estimate_dna(features: np.ndarray, share: np.ndarray, evidence: np.ndarray, min_evidence: int,
                 min_pos: int, C: float, seed: int) -> tuple[np.ndarray, dict]:
    n, D = share.shape
    est = np.full((n, D), np.nan)
    card: dict = {"method": "logistic_regression_per_dimension", "features": "genres + ALS item factors + plot "
                  "embedding + year", "positive_share_threshold": POSITIVE_SHARE, "dimensions": {}}
    labelled = evidence >= min_evidence
    for j, key in enumerate(DNA_KEYS):
        y = np.where(share[:, j] >= POSITIVE_SHARE, 1, 0)
        mask = labelled & ((share[:, j] >= POSITIVE_SHARE) | (share[:, j] == 0))
        pos, neg = int(y[mask].sum()), int((1 - y[mask]).sum())
        info = {"positives": pos, "negatives": neg}
        if pos < min_pos or neg < min_pos:
            info["status"] = "not_modelled_insufficient_labels"
            card["dimensions"][key] = info
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        cv_prob = cross_val_predict(model, features[mask], y[mask], cv=folds, method="predict_proba")[:, 1]
        info["cv_roc_auc"] = round(float(roc_auc_score(y[mask], cv_prob)), 4)
        info["status"] = "modelled"
        model.fit(features[mask], y[mask])
        est[:, j] = model.predict_proba(features)[:, 1]
        card["dimensions"][key] = info
    return est, card


def combine(share: np.ndarray, est: np.ndarray, evidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = (evidence / (evidence + 3.0))[:, None]
    obs_score = np.clip(np.nan_to_num(share, nan=0.0) / 0.5, 0, 1)
    has_est = ~np.isnan(est)
    est0 = np.nan_to_num(est, nan=0.0)
    scores = np.where(has_est, w * obs_score + (1 - w) * est0, w * obs_score)
    prov = np.zeros(share.shape, dtype=np.int8)
    prov[has_est] = 1
    prov[(evidence >= 3)[:, None] & ~np.isnan(share)] = 2
    return np.clip(scores, 0, 1).astype(np.float32), prov


def genome_dna(genome: np.ndarray, genome_tag_names: list[str]) -> tuple[np.ndarray, dict]:
    """Tag-genome evidence (MovieLens releases that include genome-scores.csv).

    The genome gives every covered movie a relevance in [0, 1] for 1,128 tags, learned by
    GroupLens from tags, ratings and reviews and validated against user surveys
    (Vig, Sen & Riedl 2012).  Dimension score = mean of the 3 highest relevances among
    the genome tags matching that dimension's vocabulary, rescaled by the catalogue's
    5th-99th percentile so 0 = typical-low and 1 = as strong as it gets."""
    D = len(DNA_KEYS)
    cols = {k: [] for k in DNA_KEYS}
    for t, name in enumerate(genome_tag_names):
        for k in tag_dimension_hits(name):
            cols[k].append(t)
    out = np.full((genome.shape[0], D), np.nan, dtype=np.float32)
    has = ~np.isnan(genome[:, 0])
    for j, k in enumerate(DNA_KEYS):
        c = cols[k]
        if not c:
            continue
        sub = np.sort(genome[has][:, c], axis=1)[:, -3:]
        raw = sub.mean(axis=1)
        lo, hi = np.percentile(raw, 5), np.percentile(raw, 99)
        out[has, j] = np.clip((raw - lo) / max(hi - lo, 1e-6), 0, 1)
    return out, {k: [genome_tag_names[t] for t in v] for k, v in cols.items()}


def compute_dna(tag_lists, classifier_features, cfg: dict, seed: int, genome: np.ndarray | None = None,
                genome_tag_names: list[str] | None = None) -> DnaResult:
    share, evidence, top = observed_dna(tag_lists)
    d = cfg["dna"]
    if genome is None:
        est, card = estimate_dna(classifier_features, share, evidence, d["min_tag_evidence"],
                                 d["min_positive_examples"], d["classifier_C"], seed)
        scores, prov = combine(share, est, evidence)
        card["observed_source"] = "community tags (lexicon match)"
    else:
        g, used = genome_dna(genome, genome_tag_names)
        has_g = ~np.isnan(g[:, 0])
        # labels for the classifier come from the genome: strong (>=0.6) vs weak (<=0.25)
        pseudo_share = np.where(g >= 0.6, 1.0, np.where(g <= 0.25, 0.0, 0.07))
        pseudo_ev = np.where(has_g, 10, 0)
        est, card = estimate_dna(classifier_features, pseudo_share, pseudo_ev, 1, d["min_positive_examples"],
                                 d["classifier_C"], seed)
        tag_scores, _ = combine(share, est, evidence)
        scores = np.where(has_g[:, None], np.nan_to_num(g), tag_scores).astype(np.float32)
        prov = np.where(has_g[:, None], 2, np.where(~np.isnan(est), 1, 0)).astype(np.int8)
        prov[(~has_g)[:, None] & (evidence >= 3)[:, None] & ~np.isnan(share)] = 2
        card["observed_source"] = "MovieLens tag genome (relevance of matching genome tags)"
        card["genome_tags_per_dimension"] = used
        card["movies_with_genome"] = int(has_g.sum())
        card["classifier_labels"] = "genome score >= 0.6 positive, <= 0.25 negative"
    card["movies_with_tags"] = int((evidence > 0).sum())
    card["movies_total"] = int(len(evidence))
    return DnaResult(scores, share, est, evidence, prov, top, card)
