"""Baseline 1: 3-sigma statistical threshold.

Values are already z-scored against each case's own normal period
(preprocess.normalise, then signed-log), so a channel is anomalous when
|z| > k (k = 3), i.e. |slog(z)| > log(1 + 3). The evaluated threshold is tuned
on validation like every other model.
Time-step score = max |z| over all channels; service score = max |z| over the
service's channels. No training is needed, which makes this the simplest
reference point and it works on any system unchanged.
"""
from __future__ import annotations

import numpy as np

from .base import Detector, masked


class ThreeSigma(Detector):
    name = "3-sigma"

    def __init__(self, k: float = 3.0):
        self.k = k                       # documented default threshold (scores are compared to k)

    def score(self, x, mask):
        a = np.abs(masked(x, mask))       # [T, S, K]
        service_scores = a.max(axis=2)    # [T, S]
        return service_scores.max(axis=1), service_scores
