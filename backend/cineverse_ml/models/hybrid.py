"""Hybrid recommender with cold-start handling, diversity re-ranking and explanations.

This one class serves the API *and* is what the offline evaluation measures, so the
numbers in the Research Lab describe the code users actually get.

Signals (each min-max normalised over the candidate pool so weights are comparable):
    content     similarity to movies the user rated highly (ContentModel)
    item_cf     item-based collaborative filtering (ItemKNN)
    als         matrix-factorisation score for the folded-in user (ImplicitALS)
    popularity  Bayesian weighted rating
    preference  overlap with the user's stated favourite genres

Weights come from config.  Collaborative weights are multiplied by n/(n + tau), where n
is the number of ratings: with 0 ratings CF is off; at n = tau it is at half strength.
That ramp *is* the cold-start strategy:
    n = 0, no genres  -> popularity (+ diversity)                  mode "cold_start_popular"
    n = 0, genres     -> popularity within favourite genres         mode "cold_start_genres"
    n < 5             -> content-heavy blend                         mode "warming_up"
    otherwise         -> full hybrid                                 mode "personalized"
New movies with no ratings still get content scores, so they can be recommended.

Final list: Maximal Marginal Relevance (MMR) re-ranking,
    pick argmax  lambda * score(i) - (1 - lambda) * max_{j in picked} sim(i, j)
to avoid ten near-identical films.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STRATEGIES = ("hybrid", "content", "collaborative", "popular")


@dataclass
class UserProfile:
    ratings: dict[int, float] = field(default_factory=dict)    # item index -> stars
    liked: set[int] = field(default_factory=set)
    disliked: set[int] = field(default_factory=set)
    favorites: set[int] = field(default_factory=set)
    exclude: set[int] = field(default_factory=set)              # watched, not interested, etc.
    preferred_genres: list[str] = field(default_factory=list)

    def effective_ratings(self) -> dict[int, float]:
        eff = dict(self.ratings)
        for i in self.favorites:
            eff[i] = max(eff.get(i, 0), 5.0)
        for i in self.liked:
            eff.setdefault(i, 4.5)
        for i in self.disliked:
            eff.setdefault(i, 1.5)
        return eff


def _minmax(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    v = x[idx].astype(np.float64)
    lo, hi = np.min(v), np.max(v)
    if not np.isfinite(lo) or hi - lo < 1e-9:
        return np.zeros(len(idx))
    return (v - lo) / (hi - lo)


class HybridRecommender:
    def __init__(self, content, item_knn, als, popularity_scores: np.ndarray, counts: np.ndarray,
                 genre_sets: list[set[str]], titles: list[str], cfg: dict, semantic: np.ndarray,
                 content_only: np.ndarray | None = None, tmdb_votes: np.ndarray | None = None,
                 formats: dict | None = None):
        self.content, self.item_knn, self.als = content, item_knn, als
        self.pop = popularity_scores
        self.counts = counts
        self.genre_sets = genre_sets
        self.titles = titles
        self.cfg = cfg["hybrid"]
        self.semantic = semantic
        self.n = len(popularity_scores)
        self.standup = (formats or {}).get("standup")
        if self.standup is None:
            self.standup = np.zeros(self.n, np.float32)
        self.content_only = np.asarray(content_only, dtype=bool) if content_only is not None else np.zeros(self.n, bool)
        self.tmdb_votes = np.asarray(tmdb_votes, dtype=float) if tmdb_votes is not None else np.zeros(self.n)

    # ------------------------------------------------------------------ signals
    def signals(self, profile: UserProfile, strategy: str = "hybrid") -> tuple[dict, dict, dict, int]:
        eff = profile.effective_ratings()
        n_r = len(eff)
        like_t = self.cfg["like_threshold"]
        sig, evid = {}, {}
        w = dict(self.cfg["weights"])
        ramp = n_r / (n_r + self.cfg["cf_ramp_tau"])
        n_liked = sum(1 for r in eff.values() if r >= like_t)

        if strategy in ("hybrid", "content") and n_liked:
            sig["content"], evid["content"] = self.content.score_profile(eff, like_t)
        if strategy in ("hybrid", "collaborative") and n_r:
            sig["item_cf"], evid["item_cf"] = self.item_knn.score_profile(eff)
            sig["als"] = self.als.score_profile(eff)
        if strategy in ("hybrid", "popular") or n_r == 0:
            sig["popularity"] = self.pop
        if profile.preferred_genres and strategy in ("hybrid", "popular"):
            pg = set(profile.preferred_genres)
            sig["preference"] = np.array([len(gs & pg) / max(1, len(gs)) if gs else 0 for gs in self.genre_sets],
                                         np.float32)

        weights = {}
        for k in sig:
            base = w.get(k, 0.0)
            if k in ("item_cf", "als"):
                base *= ramp if strategy == "hybrid" else 1.0
            if k == "popularity" and strategy == "hybrid" and n_r:
                base *= max(0.25, 1 - ramp)          # popularity fades as we learn the user
            if k == "preference" and strategy == "hybrid" and n_r == 0:
                base = 0.5
            weights[k] = base
        if strategy == "popular":
            weights = {k: (1.0 if k == "popularity" else 0.6) for k in sig}
        return sig, evid, weights, n_r

    def mode(self, profile: UserProfile) -> str:
        n_r = len(profile.effective_ratings())
        if n_r == 0:
            return "cold_start_genres" if profile.preferred_genres else "cold_start_popular"
        return "warming_up" if n_r < 5 else "personalized"

    # ------------------------------------------------------------------ ranking
    def recommend(self, profile: UserProfile, k: int = 20, strategy: str = "hybrid", diversify: bool = True,
                  explain: bool = True, candidate_mask: np.ndarray | None = None) -> dict:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy}")
        sig, evid, weights, n_r = self.signals(profile, strategy)
        if not any(v > 0 for v in weights.values()):      # e.g. "content" with no liked movies yet
            sig, weights = {"popularity": self.pop}, {"popularity": 1.0}
        excluded = set(profile.ratings) | profile.liked | profile.disliked | profile.favorites | profile.exclude
        allowed = np.ones(self.n, bool)
        if excluded:
            allowed[list(excluded)] = False
        if candidate_mask is not None:
            allowed &= candidate_mask
        # Format gate: stand-up specials are a different kind of watch from comedy films.  Until the user rates or
        # likes one, confirmed specials are left out and likely ones are down-ranked (never hidden on a guess).
        eff_all = profile.effective_ratings()
        likes_standup = any(r >= 3.5 and self.standup[i] >= 0.5 for i, r in eff_all.items())
        notes = []
        if not likes_standup and (self.standup == 1.0).any():
            allowed &= self.standup < 1.0
            notes.append("Stand-up specials are left out until you rate or like one.")
        # candidate pool: union of the top items of each active signal
        pool_n = self.cfg["candidate_pool"]
        pool: set[int] = set()
        for key, s in sig.items():
            if weights.get(key, 0) <= 0:
                continue
            s2 = np.where(allowed, s, -np.inf)
            top = np.argpartition(-s2, min(pool_n, self.n - 1))[:pool_n]
            pool.update(int(i) for i in top if allowed[i])
        if not pool:
            pool = set(np.where(allowed)[0][:pool_n].tolist())
        idx = np.fromiter(pool, dtype=np.int64)
        norm = {k2: _minmax(s, idx) for k2, s in sig.items()}
        total_w = sum(weights.values()) or 1.0
        score = sum(weights[k2] * norm[k2] for k2 in norm) / total_w
        if not likes_standup:
            score = score * np.where(self.standup[idx] == 0.5, 0.6, 1.0)
        contrib = {k2: weights[k2] * norm[k2] / total_w for k2 in norm}

        order = self._mmr(idx, score, k, self.cfg["mmr_lambda"]) if diversify else np.argsort(-score)[:k]
        eff = profile.effective_ratings()
        top_genres = self._user_top_genres(eff)
        items = []
        for pos in order:
            i = int(idx[pos])
            breakdown = {k2: round(float(contrib[k2][pos]), 4) for k2 in contrib}
            item = {"index": i, "score": round(float(score[pos]), 4), "breakdown": breakdown}
            if explain:
                item["explanation"] = self._explain(i, breakdown, evid, eff, top_genres, n_r)
            items.append(item)
        return {"mode": self.mode(profile), "strategy": strategy, "n_ratings": n_r, "notes": notes,
                "weights": {k2: round(v / total_w, 3) for k2, v in weights.items()}, "items": items}

    def _mmr(self, idx: np.ndarray, score: np.ndarray, k: int, lam: float) -> list[int]:
        E = self.semantic[idx]
        picked: list[int] = []
        max_sim = np.zeros(len(idx))
        avail = np.ones(len(idx), bool)
        for _ in range(min(k, len(idx))):
            val = lam * score - (1 - lam) * max_sim
            val[~avail] = -np.inf
            j = int(np.argmax(val))
            picked.append(j)
            avail[j] = False
            max_sim = np.maximum(max_sim, E @ E[j])
        return picked

    def _user_top_genres(self, eff: dict[int, float]) -> list[str]:
        counts: dict[str, float] = {}
        for i, r in eff.items():
            if r >= self.cfg["like_threshold"]:
                for g in self.genre_sets[i]:
                    counts[g] = counts.get(g, 0) + 1
        return [g for g, _ in sorted(counts.items(), key=lambda x: -x[1])[:3]]

    # ------------------------------------------------------------------ explanations
    def _explain(self, i: int, breakdown: dict, evid: dict, eff: dict, top_genres: list[str], n_r: int) -> dict:
        reasons = []
        primary = max(breakdown, key=breakdown.get) if breakdown else None
        for key in sorted(breakdown, key=breakdown.get, reverse=True):
            if breakdown[key] <= 0.02:
                continue
            if key == "content" and "content" in evid and evid["content"][i] >= 0:
                e = int(evid["content"][i])
                pair = self.content.explain_pair(e, i)
                detail = "; ".join(pair["reasons"][:2]) or "similar overall profile"
                reasons.append({"signal": "content", "text": f"Because you rated {self.titles[e]} "
                                f"{eff.get(e, 0):g}★ — {detail}.", "evidence_index": e})
            elif key == "item_cf" and "item_cf" in evid and evid["item_cf"][i] >= 0:
                e = int(evid["item_cf"][i])
                reasons.append({"signal": "item_cf", "text": f"Viewers who rated {self.titles[e]} highly also "
                                f"tended to rate this highly.", "evidence_index": e})
            elif key == "als":
                reasons.append({"signal": "als", "text": f"Fits the taste pattern learned from your {n_r} "
                                f"rating{'s' if n_r != 1 else ''} (matrix factorisation)."})
            elif key == "popularity" and self.content_only[i]:
                v = self.tmdb_votes[i]
                reasons.append({"signal": "popularity", "text": f"Recent release, well reviewed on TMDB "
                                f"({self.pop[i]:.2f} on the MovieLens scale"
                                + (f", from {int(v):,} TMDB votes)." if v == v and v > 0 else ").")})
            elif key == "popularity":
                reasons.append({"signal": "popularity", "text": f"Highly rated by the community: "
                                f"{self.pop[i]:.2f} weighted average across {int(self.counts[i])} ratings."})
            elif key == "preference":
                g = sorted(self.genre_sets[i])
                reasons.append({"signal": "preference", "text": f"Matches your favourite genres ({', '.join(g)})."})
        discovery = bool(top_genres) and not (self.genre_sets[i] & set(top_genres))
        if discovery:
            reasons.append({"signal": "discovery", "text": "A discovery outside the genres you usually rate highly."})
        return {"primary_signal": primary, "reasons": reasons[:3], "discovery": discovery}
