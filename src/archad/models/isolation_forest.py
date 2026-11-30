"""Baseline 2: Isolation Forest (Liu et al., 2008) on windowed features.

For each sliding window we compute per-channel summary features
(mean, std, last value, max |value|) over the masked service tensor and feed
them to an Isolation Forest trained on windows from the NORMAL period of the
training cases of one system. Score = negative IF score_samples (higher = more
anomalous).

Service attribution: an Isolation Forest is not decomposable per feature, so
for root-cause ranking we use each service's mean |z| over the window - the
same magnitude principle as the 3-sigma baseline - and document this as a
limitation of the baseline.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from .base import Detector, masked


def window_features(x: np.ndarray, mask: np.ndarray, length: int) -> np.ndarray:
    """[T,S,K] -> [T-length+1, 4*S*K] features for windows ending at each step."""
    xm = masked(x, mask).reshape(len(x), -1)            # [T, F]
    T, F = xm.shape
    csum = np.cumsum(np.vstack([np.zeros((1, F)), xm]), axis=0)
    csq = np.cumsum(np.vstack([np.zeros((1, F)), xm**2]), axis=0)
    n = length
    mean = (csum[n:] - csum[:-n]) / n
    var = np.maximum((csq[n:] - csq[:-n]) / n - mean**2, 0)
    last = xm[n - 1:]
    # rolling max |x| via strided view (window length is small)
    from numpy.lib.stride_tricks import sliding_window_view
    amax = sliding_window_view(np.abs(xm), n, axis=0).max(axis=-1)
    return np.hstack([mean, np.sqrt(var), last, amax]).astype(np.float32)


class IForestDetector(Detector):
    name = "isolation-forest"

    def __init__(self, window: int = 60, n_estimators: int = 200, max_samples: int | str = 256,
                 seed: int = 42, train_stride: int = 5):
        self.window = window
        self.train_stride = train_stride
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                                     random_state=seed, n_jobs=-1)

    def fit(self, normal_series, val_series=None):
        feats = [window_features(x, m, self.window)[:: self.train_stride] for x, m in normal_series]
        self.model.fit(np.vstack(feats))
        return self

    def score(self, x, mask):
        T, S, _ = x.shape
        f = window_features(x, mask, self.window)
        s = -self.model.score_samples(f)
        scores = np.full(T, np.nan)
        scores[self.window - 1:] = s
        # service attribution: rolling mean |z| per service
        a = np.abs(masked(x, mask)).mean(axis=2)          # [T, S]
        c = np.cumsum(np.vstack([np.zeros((1, S)), a]), axis=0)
        svc = np.full((T, S), np.nan)
        svc[self.window - 1:] = (c[self.window:] - c[:-self.window]) / self.window
        return scores, svc
