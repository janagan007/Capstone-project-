"""Improved model 1 (architecture-agnostic): LSTM autoencoder (Malhotra et al., 2016).

Architecture (per system, input F = S*K features per time step):

    window [L, F] -> LSTM encoder (hidden H) -> last hidden state -> Linear -> latent z [Z]
    z repeated L times -> LSTM decoder (hidden H) -> Linear -> reconstruction [L, F]

Trained on windows from the NORMAL (pre-fault) period of training cases only, so
it learns what normal behaviour looks like; faults reconstruct badly.

* Time-step score  = mean squared reconstruction error over the last
  ``score_last`` steps of the window ending at that time step (recent steps
  react faster than the whole-window mean).
* Service score    = the same error restricted to that service's channels
  -> used to rank root-cause services.
* Loss is computed only on channels that exist (mask), so zero-padded
  services do not dominate.

The model treats the S*K features as an unordered vector: it never sees the
service dependency graph. That is exactly what makes it the
architecture-agnostic comparison point for the GNN.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .base import Detector, masked


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, latent: int = 32, layers: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B, L, F]
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])                             # [B, Z]
        rep = z.unsqueeze(1).repeat(1, x.size(1), 1)          # [B, L, Z]
        dec, _ = self.decoder(rep)
        return self.out(dec)                                  # [B, L, F]


def _windows(xf: np.ndarray, length: int, stride: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view

    w = sliding_window_view(xf, length, axis=0)               # [N, F, L]
    return np.ascontiguousarray(w[::stride].transpose(0, 2, 1))


class LSTMAEDetector(Detector):
    name = "lstm-ae"

    def __init__(self, window: int = 60, hidden: int = 64, latent: int = 32, layers: int = 1,
                 lr: float = 1e-3, batch_size: int = 128, epochs: int = 30, patience: int = 5,
                 train_stride: int = 5, score_last: int = 10, seed: int = 42,
                 device: str | None = None, verbose: bool = True):
        self.window, self.hidden, self.latent, self.layers = window, hidden, latent, layers
        self.lr, self.batch_size, self.epochs, self.patience = lr, batch_size, epochs, patience
        self.train_stride, self.score_last, self.seed = train_stride, score_last, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose
        self.model: LSTMAutoencoder | None = None
        self.history: list[dict] = []
        self.channel_mask: np.ndarray | None = None          # [S, K] union mask seen in training

    # ------------------------------------------------------------------ training
    def _stack(self, series, stride):
        ws, ms = [], []
        for x, m in series:
            xf = masked(x, m).reshape(len(x), -1).astype(np.float32)
            w = _windows(xf, self.window, stride)
            ws.append(w)
            ms.append(np.broadcast_to(m.reshape(1, 1, -1), (len(w), 1, m.size)))
        return np.concatenate(ws), np.concatenate(ms).astype(np.float32)

    def fit(self, normal_series, val_series=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        S, K = normal_series[0][1].shape
        self.channel_mask = np.any([m for _, m in normal_series], axis=0)
        X, M = self._stack(normal_series, self.train_stride)
        V, VM = self._stack(val_series, self.train_stride) if val_series else (None, None)

        self.model = LSTMAutoencoder(S * K, self.hidden, self.latent, self.layers).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        Xt, Mt = torch.from_numpy(X), torch.from_numpy(M)

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            self.model.train()
            perm = torch.randperm(len(Xt), generator=g)
            total = 0.0
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb, mb = Xt[idx].to(self.device), Mt[idx].to(self.device)
                loss = self._masked_mse(self.model(xb), xb, mb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(idx)
            train_loss = total / len(Xt)
            val_loss = self._eval_loss(V, VM) if V is not None else train_loss
            self.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                                 "seconds": round(time.time() - t0, 2)})
            if self.verbose:
                print(f"  epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}")
            if val_loss < best - 1e-5:
                best, best_state, bad = val_loss, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:                      # early stopping
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @staticmethod
    def _masked_mse(pred, target, mask):
        se = (pred - target) ** 2 * mask
        return se.sum() / (mask.sum() * pred.size(1)).clamp(min=1.0)

    @torch.no_grad()
    def _eval_loss(self, V, VM):
        self.model.eval()
        tot, n = 0.0, 0
        for i in range(0, len(V), 512):
            xb = torch.from_numpy(V[i : i + 512]).to(self.device)
            mb = torch.from_numpy(VM[i : i + 512]).to(self.device)
            tot += self._masked_mse(self.model(xb), xb, mb).item() * len(xb)
            n += len(xb)
        return tot / max(n, 1)

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score(self, x, mask):
        if self.model is None:
            raise RuntimeError("Model is not trained")
        self.model.eval()
        T, S, K = x.shape
        xf = masked(x, mask).reshape(T, -1).astype(np.float32)
        W = _windows(xf, self.window, 1)                      # [T-L+1, L, F]
        m = mask.reshape(1, 1, -1).astype(np.float32)
        errs = []
        for i in range(0, len(W), 512):
            xb = torch.from_numpy(W[i : i + 512]).to(self.device)
            rec = self.model(xb).cpu().numpy()
            se = ((rec - W[i : i + 512]) ** 2 * m)[:, -self.score_last :, :]   # [B, last, F]
            errs.append(se.mean(axis=1))                      # [B, F]
        e = np.concatenate(errs).reshape(-1, S, K)            # [N, S, K]
        cnt = np.maximum(mask.sum(axis=1), 1)                 # channels per service
        svc = e.sum(axis=2) / cnt                             # [N, S]
        tot = e.sum(axis=(1, 2)) / max(mask.sum(), 1)         # [N]
        scores = np.full(T, np.nan)
        scores[self.window - 1 :] = tot
        service_scores = np.full((T, S), np.nan)
        service_scores[self.window - 1 :] = svc
        return scores, service_scores

    # ------------------------------------------------------------------ persistence
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters()) if self.model else 0

    def save(self, path) -> None:
        torch.save({"state_dict": self.model.state_dict(),
                    "config": {k: getattr(self, k) for k in
                               ("window", "hidden", "latent", "layers", "score_last")},
                    "n_features": self.model.out.out_features,
                    "history": self.history}, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "LSTMAEDetector":
        ckpt = torch.load(path, map_location=device, weights_only=True)   # no pickle code execution
        det = cls(**ckpt["config"], device=device, verbose=False)
        det.model = LSTMAutoencoder(ckpt["n_features"], det.hidden, det.latent, det.layers)
        det.model.load_state_dict(ckpt["state_dict"])
        det.history = ckpt.get("history", [])
        return det
