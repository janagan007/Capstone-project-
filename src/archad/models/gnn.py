"""Improved model 2 (architecture-aware): graph forecasting network over the service graph.

Idea (in the spirit of GDN, Deng & Hooi, AAAI 2021, but using the KNOWN service
dependency graph instead of a learned one):

    window x[t-L .. t-1] of every service
      -> per-service temporal encoder (GRU, weights shared by all services)   h_i
      -> 2 graph-convolution layers over the service graph (Kipf & Welling)  z_i
         (each service's state is mixed with the states of the services it
          calls and is called by)
      -> linear head: forecast service i's 7 metric types at time t         x̂_i(t)

Trained on the NORMAL period of training cases to forecast the next second.
At test time a large forecast error means "this service is not behaving as its
own history and its neighbours predict":

  * time-step score  = masked mean squared forecast error over all services,
                       averaged over the last ``score_last`` steps (as LSTM-AE)
  * service score    = the same error for each service -> root-cause ranking

Ablations use the SAME model and training, only the adjacency changes:
  * graph="true"     the service dependency graph (traces + architecture)
  * graph="none"     identity matrix: no message passing (architecture-agnostic)
  * graph="shuffled" the true graph with service labels permuted (same number of
                     edges and degree sequence, wrong topology)

Because all weights are shared across services, a model trained on some
systems can be applied to a system it has never seen (leave-one-system-out).

Implemented with dense adjacency in plain PyTorch: graphs here have at most 68
nodes, so dense matrix products are fast and avoid a PyTorch Geometric install
on Windows (ADR 0006).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .base import Detector, masked


def normalised_adjacency(A: np.ndarray) -> np.ndarray:
    """D^-1/2 (A + I) D^-1/2 (Kipf & Welling 2017)."""
    A = A.astype(np.float32).copy()
    np.fill_diagonal(A, 1.0)
    d = A.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return (A * dinv[:, None]) * dinv[None, :]


def shuffled_adjacency(A: np.ndarray, seed: int) -> np.ndarray:
    """Same graph with node labels permuted: identical edge count and degrees, wrong topology."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(A))
    return A[np.ix_(p, p)]


class GraphForecaster(nn.Module):
    def __init__(self, k: int = 7, hidden: int = 32, gcn_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.k = k
        self.encoder = nn.GRU(2 * k, hidden, batch_first=True)          # input: values + channel mask
        self.gcn = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(gcn_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, x: torch.Tensor, m: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """x: [B, L, S, K], m: [S, K] float, A: [S, S] normalised -> forecast [B, S, K]."""
        B, L, S, K = x.shape
        inp = torch.cat([x, m.expand(B, L, S, K)], dim=-1)               # [B, L, S, 2K]
        inp = inp.permute(0, 2, 1, 3).reshape(B * S, L, 2 * K)
        _, h = self.encoder(inp)
        h0 = h[-1].reshape(B, S, -1)                                     # [B, S, H]
        z = h0
        for layer in self.gcn:
            z = torch.relu(layer(torch.einsum("ij,bjh->bih", A, z)))
            z = self.drop(z)
        return self.head(torch.cat([h0, z], dim=-1))                     # own state + graph context


class GraphDetector(Detector):
    """Detector wrapper. ``graph`` selects true / none / shuffled adjacency."""

    def __init__(self, graph: str = "true", window: int = 60, hidden: int = 32, gcn_layers: int = 2,
                 dropout: float = 0.1, lr: float = 1e-3, batch_size: int = 64, epochs: int = 20,
                 patience: int = 4, train_stride: int = 10, score_last: int = 10, seed: int = 42,
                 device: str | None = None, verbose: bool = True):
        if graph not in ("true", "none", "shuffled"):
            raise ValueError(graph)
        self.graph, self.window, self.hidden, self.gcn_layers = graph, window, hidden, gcn_layers
        self.dropout, self.lr, self.batch_size, self.epochs = dropout, lr, batch_size, epochs
        self.patience, self.train_stride, self.score_last, self.seed = patience, train_stride, score_last, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose
        self.model: GraphForecaster | None = None
        self.history: list[dict] = []
        self.name = {"true": "gnn", "none": "gnn-no-graph", "shuffled": "gnn-shuffled-graph"}[graph]

    # ------------------------------------------------------------ helpers
    def adjacency(self, A: np.ndarray) -> torch.Tensor:
        if self.graph == "none":
            A = np.zeros_like(A)
        elif self.graph == "shuffled":
            A = shuffled_adjacency(A, self.seed)
        return torch.from_numpy(normalised_adjacency(A)).to(self.device)

    def _samples(self, x: np.ndarray, mask: np.ndarray, stride: int):
        """Windows [N, L, S, K] and their next-step targets [N, S, K]."""
        xm = masked(x, mask).astype(np.float32)
        ends = np.arange(self.window, len(xm), stride)                   # target index
        X = np.stack([xm[e - self.window:e] for e in ends]) if len(ends) else np.zeros((0, self.window, *xm.shape[1:]), np.float32)
        Y = xm[ends]
        return X, Y

    @staticmethod
    def _loss(pred, y, m):
        se = (pred - y) ** 2 * m
        return se.sum() / (m.sum() * pred.size(0)).clamp(min=1.0)

    # ------------------------------------------------------------ training
    def fit_graphs(self, train: list[tuple], val: list[tuple] | None = None) -> "GraphDetector":
        """train/val: lists of (x [T,S,K], mask [S,K], A [S,S]) - may mix systems (LOSO)."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(self.seed)
        K = train[0][0].shape[2]
        self.model = GraphForecaster(K, self.hidden, self.gcn_layers, self.dropout).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        def batches(items, stride):
            out = []
            for x, m, A in items:
                X, Y = self._samples(x, m, stride)
                out.append((X, Y, torch.from_numpy(m.astype(np.float32)).to(self.device), self.adjacency(A)))
            return out

        tr, va = batches(train, self.train_stride), batches(val, self.train_stride) if val else None
        best, best_state, bad = np.inf, None, 0
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            self.model.train()
            # one minibatch list over all cases (cases keep their own graph)
            jobs = [(ci, s) for ci, (X, *_ ) in enumerate(tr) for s in range(0, len(X), self.batch_size)]
            rng.shuffle(jobs)
            total, n = 0.0, 0
            for ci, s in jobs:
                X, Y, m, A = tr[ci]
                idx = slice(s, s + self.batch_size)
                xb = torch.from_numpy(X[idx]).to(self.device)
                yb = torch.from_numpy(Y[idx]).to(self.device)
                loss = self._loss(self.model(xb, m, A), yb, m)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(xb)
                n += len(xb)
            train_loss = total / max(n, 1)
            val_loss = self._eval(va) if va else train_loss
            self.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                                 "seconds": round(time.time() - t0, 1)})
            if self.verbose:
                print(f"  [{self.name}] epoch {epoch:2d} train {train_loss:.4f} val {val_loss:.4f} "
                      f"({time.time() - t0:.0f}s)")
            if val_loss < best - 1e-5:
                best, best_state, bad = val_loss, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def fit(self, normal_series, val_series=None):                       # Detector interface
        raise TypeError("GraphDetector needs adjacency: use fit_graphs([(x, mask, A), ...])")

    @torch.no_grad()
    def _eval(self, items):
        self.model.eval()
        tot, n = 0.0, 0
        for X, Y, m, A in items:
            for s in range(0, len(X), 256):
                xb = torch.from_numpy(X[s:s + 256]).to(self.device)
                yb = torch.from_numpy(Y[s:s + 256]).to(self.device)
                tot += self._loss(self.model(xb, m, A), yb, m).item() * len(xb)
                n += len(xb)
        return tot / max(n, 1)

    # ------------------------------------------------------------ scoring
    @torch.no_grad()
    def score(self, x, mask, A=None):
        if A is None:
            raise TypeError("GraphDetector.score needs the adjacency matrix")
        self.model.eval()
        T, S, K = x.shape
        X, Y = self._samples(x, mask, 1)                                 # targets t = L .. T-1
        m = torch.from_numpy(mask.astype(np.float32)).to(self.device)
        At = self.adjacency(A)
        errs = []
        for s in range(0, len(X), 128):
            pred = self.model(torch.from_numpy(X[s:s + 128]).to(self.device), m, At).cpu().numpy()
            errs.append((pred - Y[s:s + 128]) ** 2 * mask[None])
        e = np.concatenate(errs)                                         # [T-L, S, K]
        # smooth over the last score_last steps (causal moving average)
        c = np.cumsum(np.concatenate([np.zeros((1, S, K)), e]), axis=0)
        idx = np.arange(len(e))
        lo = np.maximum(0, idx + 1 - self.score_last)
        sm = (c[idx + 1] - c[lo]) / (idx + 1 - lo)[:, None, None]
        cnt = np.maximum(mask.sum(axis=1), 1)
        svc = sm.sum(axis=2) / cnt                                       # [T-L, S]
        tot = sm.sum(axis=(1, 2)) / max(mask.sum(), 1)
        scores = np.full(T, np.nan)
        scores[self.window:] = tot
        service_scores = np.full((T, S), np.nan)
        service_scores[self.window:] = svc
        return scores, service_scores

    # ------------------------------------------------------------ persistence
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters()) if self.model else 0

    def save(self, path) -> None:
        torch.save({"state_dict": self.model.state_dict(), "history": self.history,
                    "config": {k: getattr(self, k) for k in ("graph", "window", "hidden", "gcn_layers",
                                                             "dropout", "score_last", "seed")}}, path)

    @classmethod
    def load(cls, path, device: str = "cpu", k: int = 7) -> "GraphDetector":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        det = cls(**ckpt["config"], device=device, verbose=False)
        det.model = GraphForecaster(k, det.hidden, det.gcn_layers, det.dropout)
        det.model.load_state_dict(ckpt["state_dict"])
        det.history = ckpt.get("history", [])
        return det
