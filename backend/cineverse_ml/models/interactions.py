"""Sparse user-item interaction matrices (LEARNING_GUIDE chapters E and I).

MovieLens is ~98% empty, so the rating matrix is stored in CSR (compressed sparse row)
format: memory is proportional to the number of ratings, not users x movies.
Item columns are aligned to the feature index (MovieFeatures.movie_ids) so every model
shares one item numbering.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Interactions:
    user_ids: np.ndarray            # external user id for each row
    R: sp.csr_matrix                # explicit ratings (0 = not rated)
    timestamps: sp.csr_matrix       # same sparsity pattern as R

    @property
    def n_users(self) -> int:
        return self.R.shape[0]

    @property
    def n_items(self) -> int:
        return self.R.shape[1]

    def user_index(self) -> dict[int, int]:
        return {int(u): i for i, u in enumerate(self.user_ids)}


def build_interactions(ratings: pd.DataFrame, item_index: dict[int, int]) -> Interactions:
    r = ratings[ratings["movie_id"].isin(item_index.keys())]
    user_ids = np.sort(r["user_id"].unique())
    uidx = {int(u): i for i, u in enumerate(user_ids)}
    rows = r["user_id"].map(uidx).to_numpy()
    cols = r["movie_id"].map(item_index).to_numpy()
    shape = (len(user_ids), len(item_index))
    R = sp.csr_matrix((r["rating"].to_numpy(np.float32), (rows, cols)), shape=shape)
    TS = sp.csr_matrix((r["timestamp"].to_numpy(np.float64), (rows, cols)), shape=shape)
    return Interactions(user_ids=user_ids, R=R, timestamps=TS)


def profile_vector(ratings: dict[int, float], n_items: int) -> sp.csr_matrix:
    """A single user's ratings {item_idx: rating} as a 1 x n_items sparse row."""
    if not ratings:
        return sp.csr_matrix((1, n_items), dtype=np.float32)
    idx = np.fromiter(ratings.keys(), dtype=np.int64)
    val = np.fromiter(ratings.values(), dtype=np.float32)
    return sp.csr_matrix((val, (np.zeros_like(idx), idx)), shape=(1, n_items))
