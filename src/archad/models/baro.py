"""Reference RCA method: BARO (Pham, Ha and Zhang, FSE 2024), faithful re-implementation.

Mirrors ``RCAEval.e2e.baro`` (the authors' code) step by step so the reference
numbers are comparable with the benchmark:

1. split at the injection time into a normal and an anomalous part;
2. in EACH part, drop columns that are constant (RCAEval ``drop_constant``) and
   convert ``*_mem`` from bytes to MB; keep only columns present in both parts;
3. fit sklearn ``RobustScaler`` (median / IQR) on the normal part of each
   metric and score the metric by its maximum scaled value in the anomalous part;
4. rank metrics by that score.

We then map metric ranks to service ranks (first occurrence of each service),
which is how RCAEval's service-level (coarse-grained) accuracy is computed.
Runs on UNSCALED values (``<case>.raw.parquet``). Verified against the
authors' implementation on our processed cases (identical rankings).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from ..data.preprocess import split_column


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, (df != df.iloc[0]).any()]                       # drop_constant
    mem = [c for c in df.columns if c.endswith("_mem")]
    if mem:
        df = df.copy()
        df[mem] = df[mem] / 1e6                                     # convert_mem_mb
    return df


def baro_metric_rank(wide: pd.DataFrame, labels: np.ndarray) -> list[str]:
    normal = _prep(wide[labels == 0])
    anomal = _prep(wide[labels == 1])
    cols = [c for c in normal.columns if c in anomal.columns]
    scores = []
    for c in cols:
        scaler = RobustScaler().fit(normal[c].to_numpy().reshape(-1, 1))
        z = scaler.transform(anomal[c].to_numpy().reshape(-1, 1))[:, 0]
        scores.append((c, float(z.max())))
    scores.sort(key=lambda x: x[1], reverse=True)                   # stable, like RCAEval
    return [c for c, _ in scores]


def baro_rank(wide: pd.DataFrame, labels: np.ndarray) -> list[str]:
    services: list[str] = []
    for m in baro_metric_rank(wide, labels):
        s = split_column(m)[0]
        if s not in services:
            services.append(s)
    return services
