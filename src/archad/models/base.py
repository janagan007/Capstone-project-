"""Common interface for every detector, so training/evaluation code is model-agnostic.

Every model consumes the shared service tensor (ADR 0002):
    x    : [T, S, K]  z-scored values for one case (time x service x metric type)
    mask : [S, K]     which channels exist
and returns
    scores         : [T]     anomaly score per time step (higher = more anomalous;
                              NaN for the first window-1 steps a windowed model cannot score)
    service_scores : [T, S]  per-service anomaly contribution (used for root-cause ranking)
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Detector(ABC):
    name: str = "detector"

    def fit(self, normal_series: list[tuple[np.ndarray, np.ndarray]],
            val_series: list[tuple[np.ndarray, np.ndarray]] | None = None) -> "Detector":
        """Fit on NORMAL data only: list of (x [T,S,K], mask [S,K]). Default: nothing to fit."""
        return self

    @abstractmethod
    def score(self, x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores [T], service_scores [T, S])."""


def masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero out channels that do not exist (broadcast [S,K] over time)."""
    return np.where(mask[None, :, :], x, 0.0)


def rank_services(service_scores: np.ndarray, labels_or_mask: np.ndarray, services: list[str]) -> list[str]:
    """Rank services by their maximum score over the anomalous period.

    ``labels_or_mask`` selects the time steps used (RCAEval protocol: the
    period after the fault injection time).
    """
    sel = service_scores[labels_or_mask.astype(bool)]
    sel = np.nan_to_num(sel, nan=-np.inf)
    agg = sel.max(axis=0) if len(sel) else np.zeros(len(services))
    order = np.argsort(-agg, kind="stable")
    return [services[i] for i in order]
