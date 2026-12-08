"""Neural Collaborative Filtering - NeuMF (He et al., 2017).  LEARNING_GUIDE chapter M.

Two towers share the task of scoring a (user, item) pair:
  GMF : p_u ⊙ q_i                                  (generalised matrix factorisation)
  MLP : MLP([p'_u ; q'_i])  with ReLU + dropout     (learns non-linear interactions)
  score = sigmoid( w^T [GMF ; MLP] )

Training data: implicit positives (rating >= 4) and `negatives_per_positive` randomly
sampled unrated items per positive, refreshed every epoch.  Loss: binary cross-entropy.
Optimiser: Adam with L2 weight decay; dropout for regularisation.
Validation: each user's most recent training positive is held out (leave-last-one-out);
early stopping watches validation NDCG@10 against 99 sampled negatives, and the best
weights are checkpointed.

It is retained only as a research model.  The Research Lab compares it to the simpler
baselines on the same split; it is not used to serve recommendations unless it wins.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def available() -> bool:
    return torch is not None


if torch is not None:
    class NeuMF(nn.Module):
        def __init__(self, n_users: int, n_items: int, dim: int, layers: list[int], dropout: float):
            super().__init__()
            self.gmf_u = nn.Embedding(n_users, dim)
            self.gmf_i = nn.Embedding(n_items, dim)
            self.mlp_u = nn.Embedding(n_users, dim)
            self.mlp_i = nn.Embedding(n_items, dim)
            mods, d_in = [], 2 * dim
            for d_out in layers:
                mods += [nn.Linear(d_in, d_out), nn.ReLU(), nn.Dropout(dropout)]
                d_in = d_out
            self.mlp = nn.Sequential(*mods)
            self.out = nn.Linear(dim + d_in, 1)
            for emb in (self.gmf_u, self.gmf_i, self.mlp_u, self.mlp_i):
                nn.init.normal_(emb.weight, std=0.01)

        def forward(self, u, i):
            g = self.gmf_u(u) * self.gmf_i(i)
            m = self.mlp(torch.cat([self.mlp_u(u), self.mlp_i(i)], dim=-1))
            return self.out(torch.cat([g, m], dim=-1)).squeeze(-1)


class NCFRecommender:
    name = "ncf"

    def __init__(self, cfg: dict, seed: int = 42):
        if torch is None:
            raise RuntimeError("PyTorch is not installed")
        self.c, self.seed = cfg, seed
        self.model = None
        self.history: list[dict] = []
        self.best_epoch = -1

    def fit(self, R: sp.csr_matrix, TS: sp.csr_matrix, checkpoint_dir: Path | None = None,
            verbose: bool = True) -> "NCFRecommender":
        c = self.c
        torch.manual_seed(self.seed)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        rng = np.random.default_rng(self.seed)
        n_u, n_i = R.shape
        P = R.copy().tocsr()
        P.data = (P.data >= c["positive_threshold"]).astype(np.float32)
        P.eliminate_zeros()
        seen = R.tocsr()
        # leave-last-one-out validation: each user's most recent positive (by timestamp)
        Rc, Tc = R.tocsr(), TS.tocsr()
        val_u, val_i = [], []
        for u in range(n_u):
            s, e = Rc.indptr[u], Rc.indptr[u + 1]
            pos = Rc.data[s:e] >= c["positive_threshold"]
            if pos.sum() >= 3:
                val_u.append(u)
                val_i.append(int(Rc.indices[s:e][pos][np.argmax(Tc.data[s:e][pos])]))
        hold = sp.csr_matrix((np.ones(len(val_u), np.float32), (val_u, val_i)), shape=P.shape)
        Ptrain = (P - P.multiply(hold)).tocsr()
        Ptrain.eliminate_zeros()
        coo = Ptrain.tocoo()
        pos_u, pos_i = coo.row.astype(np.int64), coo.col.astype(np.int64)
        val_u, val_i = np.array(val_u), np.array(val_i)
        if len(val_u) > 3000:
            pick = rng.choice(len(val_u), 3000, replace=False)
            val_u, val_i = val_u[pick], val_i[pick]
        val_negs = rng.integers(0, n_i, (len(val_u), 99))

        self.model = NeuMF(n_u, n_i, c["embedding_dim"], c["mlp_layers"], c["dropout"])
        opt = torch.optim.Adam(self.model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        best, patience, best_state = -1.0, 0, None
        neg_k = c["negatives_per_positive"]
        for epoch in range(c["max_epochs"]):
            t0 = time.time()
            self.model.train()
            neg_i = rng.integers(0, n_i, len(pos_u) * neg_k)
            u_all = np.concatenate([pos_u, np.repeat(pos_u, neg_k)])
            i_all = np.concatenate([pos_i, neg_i])
            y_all = np.concatenate([np.ones(len(pos_u)), np.zeros(len(neg_i))]).astype(np.float32)
            perm = rng.permutation(len(u_all))
            total = 0.0
            bs = c["batch_size"]
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                u = torch.from_numpy(u_all[b]); i = torch.from_numpy(i_all[b]); y = torch.from_numpy(y_all[b])
                opt.zero_grad()
                loss = loss_fn(self.model(u, i), y)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b)
            ndcg = self._val_ndcg(val_u, val_i, val_negs)
            rec = {"epoch": epoch + 1, "train_bce": round(total / len(perm), 5), "val_ndcg@10": round(ndcg, 5),
                   "seconds": round(time.time() - t0, 1)}
            self.history.append(rec)
            if verbose:
                print(f"    NCF {rec}", flush=True)
            if ndcg > best + 1e-4:
                best, patience, self.best_epoch = ndcg, 0, epoch + 1
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                if checkpoint_dir:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({"state_dict": best_state, "config": c, "epoch": epoch + 1, "val_ndcg": ndcg,
                                "n_users": n_u, "n_items": n_i}, checkpoint_dir / "ncf_best.pt")
            else:
                patience += 1
                if patience >= c["early_stopping_patience"]:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self._seen = seen
        return self

    @torch.no_grad() if torch is not None else (lambda f: f)
    def _val_ndcg(self, val_u, val_i, negs) -> float:
        self.model.eval()
        items = np.concatenate([val_i[:, None], negs], axis=1)
        u = torch.from_numpy(np.repeat(val_u, items.shape[1]))
        i = torch.from_numpy(items.ravel())
        s = self.model(u, i).numpy().reshape(items.shape)
        rank = (s[:, 1:] > s[:, :1]).sum(axis=1)
        return float(np.mean(np.where(rank < 10, 1 / np.log2(rank + 2), 0)))

    @torch.no_grad() if torch is not None else (lambda f: f)
    def score_user_row(self, row: int) -> np.ndarray:
        n_i = self.model.gmf_i.num_embeddings
        u = torch.full((n_i,), row, dtype=torch.long)
        return self.model(u, torch.arange(n_i)).numpy()

    @staticmethod
    def load(path: Path) -> "NCFRecommender":
        ck = torch.load(path, weights_only=False)
        r = NCFRecommender(ck["config"])
        c = ck["config"]
        r.model = NeuMF(ck["n_users"], ck["n_items"], c["embedding_dim"], c["mlp_layers"], c["dropout"])
        r.model.load_state_dict(ck["state_dict"])
        r.model.eval()
        return r
