"""Neighbourhood collaborative filtering (LEARNING_GUIDE chapters H and I).

Item-based CF (Sarwar et al. 2001, adjusted cosine):
    sim(i, j) = sum_u (r_ui - mu_u)(r_uj - mu_u) / (||.|| ||.||)  *  n_ij / (n_ij + lambda)
The last factor is *significance shrinkage*: a similarity supported by only two common
raters is pulled toward zero.  Only the top-K neighbours of each item are kept, giving a
sparse item-item matrix S that is precomputed offline.

    score(u, j) = sum_{i in rated(u)} S[i, j] * (r_ui - mu_u)  /  (sum |S[i, j]| + 1)

User-based CF mirrors this over users and is computed at request time against the
training population (only feasible because it touches one user row at a time).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


def _center_rows(R: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    R = R.tocsr().astype(np.float32)
    counts = np.diff(R.indptr)
    sums = np.asarray(R.sum(axis=1)).ravel()
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    C = R.copy()
    C.data = C.data - np.repeat(means, counts)
    C.data[C.data == 0] = 1e-6  # keep sparsity pattern: a rating equal to the mean is still an observation
    return C, means


def _top_k_rows(dense: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, dense.shape[1] - 1)
    idx = np.argpartition(-dense, k, axis=1)[:, :k]
    vals = np.take_along_axis(dense, idx, axis=1)
    return idx, vals


class ItemKNN:
    name = "item_cf"

    def __init__(self, neighbors: int = 50, shrinkage: float = 10.0, min_common_users: int = 2):
        self.k, self.shrink, self.min_common = neighbors, shrinkage, min_common_users
        self.S: sp.csr_matrix | None = None

    def fit(self, R: sp.csr_matrix, block: int = 512) -> "ItemKNN":
        C, _ = _center_rows(R)
        Cc = normalize(C.tocsc(), axis=0)          # column-normalised -> dot product = cosine
        B = (R > 0).astype(np.float32).tocsc()
        n = R.shape[1]
        rows, cols, vals = [], [], []
        for start in range(0, n, block):
            stop = min(n, start + block)
            num = (Cc[:, start:stop].T @ Cc).toarray()
            common = (B[:, start:stop].T @ B).toarray()
            denom = common + self.shrink
            sim = num * np.divide(common, denom, out=np.zeros_like(common), where=denom > 0)
            sim[common < self.min_common] = 0.0
            sim[np.arange(stop - start), np.arange(start, stop)] = 0.0
            idx, v = _top_k_rows(sim, self.k)
            keep = v > 0
            r = np.repeat(np.arange(start, stop), idx.shape[1]).reshape(idx.shape)
            rows.append(r[keep]); cols.append(idx[keep]); vals.append(v[keep])
        self.S = sp.csr_matrix((np.concatenate(vals).astype(np.float32),
                                (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        return self

    def score_profile(self, ratings: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (scores, evidence_item) where evidence_item[j] is the rated item contributing most."""
        assert self.S is not None
        n = self.S.shape[0]
        if not ratings:
            return np.zeros(n, np.float32), np.full(n, -1)
        items = np.fromiter(ratings.keys(), dtype=np.int64)
        r = np.fromiter(ratings.values(), dtype=np.float32)
        dev = r - r.mean() if len(r) > 1 else r - 3.5
        sub = self.S[items]                                   # |rated| x n
        num = np.asarray(sub.T @ dev).ravel()
        den = np.asarray(abs(sub).sum(axis=0)).ravel()
        scores = num / (den + 1.0)
        contrib = sub.multiply(dev[:, None]).tocsc()
        evidence = np.full(n, -1)
        dense = contrib.toarray() if contrib.shape[0] * n < 5e7 else None
        if dense is not None and dense.size:
            best = dense.argmax(axis=0)
            has = dense.max(axis=0) > 0
            evidence[has] = items[best[has]]
        return scores.astype(np.float32), evidence


class UserKNN:
    name = "user_cf"

    def __init__(self, neighbors: int = 40, shrinkage: float = 10.0):
        self.k, self.shrink = neighbors, shrinkage
        self.C: sp.csr_matrix | None = None
        self.Cn: sp.csr_matrix | None = None
        self.B: sp.csr_matrix | None = None

    def fit(self, R: sp.csr_matrix) -> "UserKNN":
        self.C, _ = _center_rows(R)
        self.Cn = normalize(self.C, axis=1).tocsr()
        self.B = (R > 0).astype(np.float32).tocsr()
        return self

    def score_profile(self, ratings: dict[int, float], exclude_row: int | None = None) -> np.ndarray:
        assert self.C is not None and self.Cn is not None and self.B is not None
        n_items = self.C.shape[1]
        if not ratings:
            return np.zeros(n_items, np.float32)
        items = np.fromiter(ratings.keys(), dtype=np.int64)
        r = np.fromiter(ratings.values(), dtype=np.float32)
        dev = r - r.mean() if len(r) > 1 else r - 3.5
        dev[dev == 0] = 1e-6
        u = sp.csr_matrix((dev, (np.zeros_like(items), items)), shape=(1, n_items))
        u = normalize(u)
        sim = np.asarray((self.Cn @ u.T).todense()).ravel()
        common = np.asarray(self.B[:, items].sum(axis=1)).ravel()
        sim = sim * common / (common + self.shrink)
        if exclude_row is not None:
            sim[exclude_row] = 0
        k = min(self.k, len(sim) - 1)
        nb = np.argpartition(-sim, k)[:k]
        nb = nb[sim[nb] > 0]
        if len(nb) == 0:
            return np.zeros(n_items, np.float32)
        w = sim[nb]
        num = np.asarray(self.C[nb].T @ w).ravel()
        den = np.asarray(self.B[nb].T @ np.abs(w)).ravel()
        return (num / (den + 1.0)).astype(np.float32)
