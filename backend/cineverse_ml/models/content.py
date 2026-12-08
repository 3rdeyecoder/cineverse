"""Content-based similarity and recommendation (LEARNING_GUIDE chapters H and I).

sim(a, b) = sum_c w_c * a_c(a) * a_c(b) * cos_c(a, b)  /  sum_c w_c * a_c(a) * a_c(b)

c ranges over feature views {genre, tags, plot, dna, semantic, people}; a_c(x) is 1 when
movie x has data for view c.  Renormalising over available views means a movie without a
plot is compared on what it *does* have.  Weights live in config/model_config.json.

A similarity score describes how alike two movies' recorded characteristics are.  It is
not a measure of quality.
"""
from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from cineverse_ml.dna.lexicon import DNA_BY_KEY, DNA_KEYS

_META_TAG = re.compile(r"(^\d+$|^\d{4}|bd-|blu-?ray|dvd|netflix|imdb|tivo|seen|^own|watch|queue|to see|bechdel|"
                       r"boring|^bad |overrated|predictable|clv|btaege|erlend|library|criterion|registry|oscar|"
                       r"academy award|afi |acting|^good |^great |^excellent|nudity|r\)|^\(|stupid|^ok$|^fun$)")


def informative_shared_tags(a_tags: list[str], b_tags: list[str], limit: int = 5, min_each: int = 2) -> list[str]:
    """Shared community tags, skipping housekeeping/opinion tags and one-off tags."""
    from collections import Counter
    ca, cb = Counter(a_tags), Counter(b_tags)
    shared = [t for t in ca if t in cb and ca[t] >= min_each and cb[t] >= min_each and not _META_TAG.search(t)]
    return sorted(shared, key=lambda t: -min(ca[t], cb[t]))[:limit]


COMPONENTS = ("genome", "genre", "tags", "plot", "dna", "semantic", "people")


class ContentModel:
    name = "content"

    def __init__(self, features, dna_scores: np.ndarray, weights: dict[str, float]):
        self.f = features
        self.weights = {c: float(weights.get(c, 0.0)) for c in COMPONENTS}
        self.dna = normalize(dna_scores - dna_scores.mean(axis=0) * 0.5).astype(np.float32)
        self.dna_raw = dna_scores
        self.avail = {c: features.available[c].astype(np.float32) for c in COMPONENTS}
        self.neighbors: np.ndarray | None = None
        self.neighbor_scores: np.ndarray | None = None

    # ------------------------------------------------------------------ component similarities
    def _views(self):
        return {"genome": self.f.genome, "genre": self.f.genre, "tags": self.f.tags, "plot": self.f.plot, "people": self.f.people,
                "semantic": self.f.semantic, "dna": self.dna}

    def component_matrix(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for c, M in self._views().items():
            if self.weights[c] <= 0:
                continue
            A = M[rows]
            S = A @ M.T
            out[c] = S.toarray() if sp.issparse(S) else np.asarray(S)
        return out

    def combine(self, rows: np.ndarray, comps: dict[str, np.ndarray]) -> np.ndarray:
        num = np.zeros((len(rows), self.f.n), np.float32)
        den = np.zeros_like(num)
        for c, S in comps.items():
            w = self.weights[c] * np.outer(self.avail[c][rows], self.avail[c])
            num += w * S
            den += w
        sim = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        # Evidence factor: renormalising over available views alone lets a film with almost no data (genre only)
        # look "very similar".  Scale by sqrt(share of the total weight that was actually comparable).
        total = sum(self.weights[c] for c in comps) or 1.0
        return sim * np.sqrt(den / total)

    def similarity_rows(self, rows: np.ndarray) -> np.ndarray:
        return self.combine(rows, self.component_matrix(rows))

    # ------------------------------------------------------------------ offline neighbour index
    def fit_neighbors(self, k: int = 30, block: int = 1024) -> "ContentModel":
        n = self.f.n
        block = max(64, min(block, int(2.5e7 // max(n, 1))))
        k = min(k, n - 1)
        nb = np.zeros((n, k), np.int32)
        sc = np.zeros((n, k), np.float32)
        for s in range(0, n, block):
            rows = np.arange(s, min(n, s + block))
            S = self.similarity_rows(rows)
            S[np.arange(len(rows)), rows] = -np.inf
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            vals = np.take_along_axis(S, idx, axis=1)
            order = np.argsort(-vals, axis=1)
            nb[rows] = np.take_along_axis(idx, order, axis=1)
            sc[rows] = np.take_along_axis(vals, order, axis=1)
        self.neighbors, self.neighbor_scores = nb, sc
        return self

    # ------------------------------------------------------------------ explanations
    def explain_pair(self, a: int, b: int, movies_meta: list[dict] | None = None) -> dict:
        comps = self.component_matrix(np.array([a]))
        parts = {}
        for c, S in comps.items():
            avail = bool(self.avail[c][a] and self.avail[c][b])
            parts[c] = {"similarity": round(float(S[0, b]), 4) if avail else None, "weight": self.weights[c],
                        "available": avail}
        total = float(self.combine(np.array([a]), comps)[0, b])
        ga = {self.f.genre_names[j] for j in self.f.genre[a].indices}
        gb = {self.f.genre_names[j] for j in self.f.genre[b].indices}
        ga_top = self.f.genome_top[a] if self.f.genome_top else []
        gb_top = set(self.f.genome_top[b]) if self.f.genome_top else set()
        shared_tags = [t for t in ga_top if t in gb_top and not _META_TAG.search(t)][:5]
        tag_source = "tag genome"
        if not shared_tags:
            shared_tags = informative_shared_tags(self.f.tag_lists[a], self.f.tag_lists[b])
            tag_source = "community tags"
        dims = [DNA_BY_KEY[k].label for j, k in enumerate(DNA_KEYS)
                if self.dna_raw[a, j] >= 0.45 and self.dna_raw[b, j] >= 0.45]
        reasons = []
        if ga & gb:
            reasons.append(f"Both are {', '.join(sorted(ga & gb))}")
        if shared_tags:
            reasons.append("Both strongly associated with: " + ", ".join(shared_tags[:4]))
        if dims:
            reasons.append("Shared DNA traits: " + ", ".join(dims))
        if movies_meta:
            ma, mb = movies_meta[a], movies_meta[b]
            if ma.get("director") and ma.get("director") == mb.get("director"):
                reasons.append(f"Same director ({ma['director']})")
            shared_cast = set(ma.get("cast") or []) & set(mb.get("cast") or [])
            if shared_cast:
                reasons.append("Shared cast: " + ", ".join(sorted(shared_cast)[:3]))
        if parts.get("plot", {}).get("similarity") and parts["plot"]["similarity"] > 0.15:
            reasons.append("Similar plot language")
        return {"similarity": round(total, 4), "components": parts, "shared_genres": sorted(ga & gb),
                "shared_tags": shared_tags, "shared_tags_source": tag_source, "shared_dna": dims, "reasons": reasons}

    # ------------------------------------------------------------------ recommendation
    def score_profile(self, ratings: dict[int, float], like_threshold: float = 4.0
                      ) -> tuple[np.ndarray, np.ndarray]:
        """score_j = mean over liked items of sim(i, j) * weight(r_i) - 0.5 * mean sim to disliked.
        Returns (scores, evidence item = most similar liked item)."""
        n = self.f.n
        if not ratings:
            return np.zeros(n, np.float32), np.full(n, -1)
        liked = [(i, r) for i, r in ratings.items() if r >= like_threshold]
        disliked = [i for i, r in ratings.items() if r <= 2.5]
        scores = np.zeros(n, np.float32)
        evidence = np.full(n, -1)
        if liked:
            rows = np.array([i for i, _ in liked])
            w = np.array([1.0 + (r - like_threshold) for _, r in liked], np.float32)
            S = self.similarity_rows(rows)
            scores += (w[:, None] * S).sum(axis=0) / w.sum()
            evidence = rows[S.argmax(axis=0)]
        if disliked:
            S = self.similarity_rows(np.array(disliked))
            scores -= 0.5 * S.mean(axis=0)
        return scores, evidence
