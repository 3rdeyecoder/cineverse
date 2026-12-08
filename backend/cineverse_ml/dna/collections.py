"""Discovery collections, each defined by an explicit, documented rule.

Every collection is a filter + ranking over data the pipeline actually has:
  * bayes_pct      percentile of the Bayesian weighted rating (community ratings)
  * popularity_pct percentile of the number of ratings
  * DNA scores     tag-grounded dimensions (see dna/scoring.py)
  * genres         MovieLens genre labels
The `rule` string is shown verbatim in the UI so users can see why a film is included.
No movie is ever placed in a collection by hand.
"""
from __future__ import annotations

import numpy as np

from cineverse_ml.dna.lexicon import DNA_KEYS

D = {k: j for j, k in enumerate(DNA_KEYS)}


def _rank(score: np.ndarray, mask: np.ndarray, limit: int) -> list[int]:
    idx = np.where(mask)[0]
    return [int(i) for i in idx[np.argsort(-score[idx])][:limit]]


def build_collections(genre_sets: list[set[str]], dna: np.ndarray, provenance: np.ndarray, bayes: np.ndarray,
                      counts: np.ndarray, cluster_of: np.ndarray, prior_m: float, limit: int = 60) -> list[dict]:
    n = len(bayes)
    order = np.argsort(np.argsort(bayes))
    bayes_pct = order / max(1, n - 1)
    pop_pct = np.argsort(np.argsort(counts)) / max(1, n - 1)
    trusted = counts >= max(5, 0.25 * prior_m)             # enough ratings to trust the average
    has_g = lambda g: np.array([g in s for s in genre_sets])  # noqa: E731
    dna_ok = provenance > 0

    def dna_rank(key: str, thr: float, extra=True, quality_w=0.4):
        j = D[key]
        mask = trusted & dna_ok[:, j] & (dna[:, j] >= thr) & extra
        return _rank((1 - quality_w) * dna[:, j] + quality_w * bayes_pct, mask, limit)

    cols = [
        dict(slug="hidden-gems", title="Hidden Gems",
             tagline="Loved by the people who found them, overlooked by everyone else.",
             rule="Bayesian rating in the top 25% AND number of ratings in the bottom half AND enough ratings to "
                  "trust the average.",
             items=_rank(bayes_pct - 0.5 * pop_pct, trusted & (bayes_pct >= 0.75) & (pop_pct <= 0.5), limit)),
        dict(slug="mind-bending", title="Mind-Bending Movies",
             tagline="Twists, loops and realities that refuse to sit still.",
             rule="Mind-Bending DNA score >= 0.5 (from viewer tags such as 'twist ending', 'nonlinear', 'surreal'), "
                  "ranked 60% DNA / 40% community rating.",
             items=dna_rank("mind_bending", 0.5)),
        dict(slug="psychological-thrillers", title="Psychological Thrillers",
             tagline="Tension that lives inside the characters' heads.",
             rule="Genre includes Thriller AND Suspenseful DNA >= 0.45.",
             items=dna_rank("suspense", 0.45, has_g("Thriller"))),
        dict(slug="emotionally-powerful", title="Emotionally Powerful Films",
             tagline="Stories that stay with you.",
             rule="Emotional DNA score >= 0.5, ranked 60% DNA / 40% community rating.",
             items=dna_rank("emotional", 0.5)),
        dict(slug="intelligent-sci-fi", title="Intelligent Science Fiction",
             tagline="Big ideas first, spectacle second.",
             rule="Genre includes Sci-Fi AND Thought-Provoking DNA >= 0.45.",
             items=dna_rank("cerebral", 0.45, has_g("Sci-Fi"))),
        dict(slug="underrated-masterpieces", title="Underrated Masterpieces",
             tagline="Top-decile ratings without top-decile fame.",
             rule="Bayesian rating in the top 10% AND number of ratings below the 70th percentile.",
             items=_rank(bayes, trusted & (bayes_pct >= 0.9) & (pop_pct < 0.7), limit)),
        dict(slug="visually-stunning", title="Visually Stunning Cinema",
             tagline="Frames worth pausing on.",
             rule="Visually Distinctive DNA score >= 0.5 (viewer tags such as 'cinematography', 'atmospheric').",
             items=dna_rank("visual", 0.5)),
        dict(slug="challenge-your-thinking", title="Movies That Challenge Your Thinking",
             tagline="Leave the theatre with more questions than answers.",
             rule="Thought-Provoking DNA >= 0.55 AND Bayesian rating in the top half.",
             items=dna_rank("cerebral", 0.55, bayes_pct >= 0.5, quality_w=0.5)),
        dict(slug="unexpected-discoveries", title="Unexpected Discoveries",
             tagline="One well-rated, lesser-known film from each corner of the catalogue.",
             rule="Movies with Bayesian rating in the top 40% and popularity below the 40th percentile, taken "
                  "round-robin across the discovered clusters so every taste region is represented.",
             items=_round_robin(cluster_of, trusted & (bayes_pct >= 0.6) & (pop_pct < 0.4), bayes, limit)),
        dict(slug="community-acclaimed", title="Acclaimed by the Community",
             tagline="The highest Bayesian-weighted ratings in the catalogue.",
             rule="Top Bayesian weighted rating among movies with enough ratings. (MovieLens has audience ratings "
                  "only; no critic scores are used or implied.)",
             items=_rank(bayes, trusted, limit)),
    ]
    return cols


def _round_robin(cluster_of: np.ndarray, mask: np.ndarray, score: np.ndarray, limit: int) -> list[int]:
    buckets: dict[int, list[int]] = {}
    for i in np.where(mask)[0][np.argsort(-score[mask])]:
        buckets.setdefault(int(cluster_of[i]), []).append(int(i))
    out: list[int] = []
    while len(out) < limit and any(buckets.values()):
        for c in sorted(buckets):
            if buckets[c]:
                out.append(buckets[c].pop(0))
                if len(out) >= limit:
                    break
    return out
