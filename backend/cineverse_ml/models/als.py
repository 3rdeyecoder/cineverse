"""Matrix factorisation with Alternating Least Squares (LEARNING_GUIDE chapters E and I).

Implicit-feedback ALS (Hu, Koren & Volinsky, 2008) adapted to explicit star ratings:

    preference p_ui = 1 if r_ui > offset else 0        (liked vs. not liked)
    confidence c_ui = 1 + alpha * |r_ui - offset| / 2.5 for observed pairs, 1 otherwise

    minimise  sum_{u,i} c_ui (p_ui - x_u . y_i)^2  +  lambda (||X||^2 + ||Y||^2)

Holding Y fixed the problem is a ridge regression per user with closed form
    x_u = (Y^T Y + Y^T (C_u - I) Y + lambda I)^{-1} Y^T C_u p_u
and symmetrically for items.  Precomputing Y^T Y means each solve only touches the
user's own observed items, so cost is O(nnz * f^2 + n * f^3) per sweep.

The same closed form *folds in* a brand-new app user from their ratings without
retraining, which is how ALS serves CINEVERSE accounts that are not in MovieLens.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class ImplicitALS:
    name = "als"

    def __init__(self, factors: int = 48, regularization: float = 0.08, alpha: float = 15.0,
                 rating_offset: float = 2.5, iterations: int = 12, seed: int = 42):
        self.f, self.reg, self.alpha, self.offset, self.iters, self.seed = (
            factors, regularization, alpha, rating_offset, iterations, seed)
        self.X: np.ndarray | None = None
        self.Y: np.ndarray | None = None
        self.loss_history: list[float] = []

    def _conf_pref(self, R: sp.csr_matrix) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        Cm = R.copy().astype(np.float64)
        Pm = R.copy().astype(np.float64)
        Cm.data = 1.0 + self.alpha * np.abs(R.data - self.offset) / 2.5
        Pm.data = (R.data > self.offset).astype(np.float64)
        return Cm, Pm

    def _solve(self, fixed: np.ndarray, Cm: sp.csr_matrix, Pm: sp.csr_matrix) -> np.ndarray:
        FtF = fixed.T @ fixed
        reg = self.reg * np.eye(self.f)
        out = np.zeros((Cm.shape[0], self.f))
        for u in range(Cm.shape[0]):
            s, e = Cm.indptr[u], Cm.indptr[u + 1]
            if s == e:
                continue
            idx = Cm.indices[s:e]
            c = Cm.data[s:e]
            p = Pm.data[s:e]
            Fu = fixed[idx]
            A = FtF + (Fu.T * (c - 1.0)) @ Fu + reg
            b = Fu.T @ (c * p)
            out[u] = np.linalg.solve(A, b)
        return out

    def _loss(self, Cm: sp.csr_matrix, Pm: sp.csr_matrix) -> float:
        X, Y = self.X, self.Y
        coo = Cm.tocoo()
        pred = np.empty(coo.nnz)
        for s in range(0, coo.nnz, 500_000):          # chunked: avoids materialising nnz x f matrices
            e = s + 500_000
            pred[s:e] = np.einsum("ij,ij->i", X[coo.row[s:e]], Y[coo.col[s:e]])
        p = Pm.tocoo().data
        obs = float(np.sum(coo.data * (p - pred) ** 2))
        # unobserved cells have c=1, p=0: sum (x.y)^2 over all minus over observed
        total_sq = float(np.trace((X.T @ X) @ (Y.T @ Y)))
        unobs = total_sq - float(np.sum(pred ** 2))
        return obs + unobs + self.reg * float((X ** 2).sum() + (Y ** 2).sum())

    def fit(self, R: sp.csr_matrix, track_loss: bool = True) -> "ImplicitALS":
        rng = np.random.default_rng(self.seed)
        n_u, n_i = R.shape
        self.X = rng.normal(0, 0.01, (n_u, self.f))
        self.Y = rng.normal(0, 0.01, (n_i, self.f))
        Cu, Pu = self._conf_pref(R.tocsr())
        Ci, Pi = Cu.T.tocsr(), Pu.T.tocsr()
        self.loss_history = []
        for _ in range(self.iters):
            self.X = self._solve(self.Y, Cu, Pu)
            self.Y = self._solve(self.X, Ci, Pi)
            if track_loss:
                self.loss_history.append(self._loss(Cu, Pu))
        self.X = self.X.astype(np.float32)
        self.Y = self.Y.astype(np.float32)
        return self

    def fold_in(self, ratings: dict[int, float]) -> np.ndarray:
        """Closed-form user vector for an unseen user (no retraining)."""
        assert self.Y is not None
        if not ratings:
            return np.zeros(self.f, np.float32)
        idx = np.fromiter(ratings.keys(), dtype=np.int64)
        r = np.fromiter(ratings.values(), dtype=np.float64)
        c = 1.0 + self.alpha * np.abs(r - self.offset) / 2.5
        p = (r > self.offset).astype(float)
        Y = self.Y.astype(np.float64)
        Fu = Y[idx]
        A = Y.T @ Y + (Fu.T * (c - 1.0)) @ Fu + self.reg * np.eye(self.f)
        return np.linalg.solve(A, Fu.T @ (c * p)).astype(np.float32)

    def score_profile(self, ratings: dict[int, float]) -> np.ndarray:
        assert self.Y is not None
        return self.Y @ self.fold_in(ratings)

    def score_user_row(self, row: int) -> np.ndarray:
        assert self.X is not None and self.Y is not None
        return self.Y @ self.X[row]
