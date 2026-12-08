"""Popularity baseline with Bayesian shrinkage (LEARNING_GUIDE chapters B and I).

score_i = WR_i = v/(v+m) * R_i + m/(v+m) * C

This is the baseline every personalised model must beat.  It recommends the same list to
everyone, so its coverage and novelty are low by construction - that trade-off is visible
in the experiment results.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class PopularityModel:
    name = "popularity"

    def __init__(self, min_votes_quantile: float = 0.8, min_votes_floor: int = 5):
        self.q, self.floor = min_votes_quantile, min_votes_floor
        self.scores: np.ndarray | None = None
        self.counts: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.global_mean = 0.0
        self.m = 0.0

    def fit(self, R: sp.csr_matrix) -> "PopularityModel":
        Rc = R.tocsc()
        counts = np.diff(Rc.indptr).astype(float)
        sums = np.asarray(Rc.sum(axis=0)).ravel()
        self.global_mean = float(sums.sum() / max(1, counts.sum()))
        rated = counts[counts > 0]
        self.m = float(max(self.floor, np.quantile(rated, self.q))) if len(rated) else float(self.floor)
        means = np.divide(sums, counts, out=np.full_like(sums, self.global_mean), where=counts > 0)
        self.scores = (counts / (counts + self.m)) * means + (self.m / (counts + self.m)) * self.global_mean
        self.counts, self.means = counts, means
        return self

    def score(self) -> np.ndarray:
        assert self.scores is not None
        return self.scores

    def interaction_probability(self) -> np.ndarray:
        """p(i) = share of all ratings that went to item i; used for novelty."""
        assert self.counts is not None
        return (self.counts + 1) / (self.counts.sum() + len(self.counts))
