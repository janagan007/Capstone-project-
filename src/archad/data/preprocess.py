"""Clean, window, label and normalise one failure case.

Pipeline for every case (each step is justified in the report):

1. Clean   - drop duplicate time header, keep p90 latency only, inf -> NaN,
             forward-fill then 0-fill (identical to RCAEval main.py, so our
             numbers are comparable with the published baselines).
2. Crop    - keep ``minutes_before`` before and ``minutes_after`` after the
             fault injection time (RCAEval default: 10 + 10 minutes).
3. Resample- put every case on an exact, regular grid (default 1 s).
4. Label   - point labels: t < inject_time -> 0, t >= inject_time -> 1.
5. Scale   - z-score each metric with mean/std fitted on the NORMAL part only
             (fitting on the whole case would leak the fault into the scaler),
             then a signed-log transform  sign(z) * log(1 + |z|).  Faults push
             z into the hundreds or thousands; hard clipping made many services
             tie at the clip value (found in the first real run, see ADR 0003),
             while the signed log keeps the ordering and keeps inputs small.
6. Reshape - aggregate metrics into a service tensor [T, S, K]
             (time x service x metric type) used by every model, so the
             baseline, the LSTM autoencoder and the GNN see the same inputs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .loader import Case, read_metrics

# Canonical metric types (node-feature channels for the GNN).
METRIC_TYPES: tuple[str, ...] = ("cpu", "mem", "latency", "workload", "error", "disk", "net")

_TYPE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("latency", re.compile(r"lat|duration|response", re.I)),
    ("cpu", re.compile(r"cpu", re.I)),
    ("mem", re.compile(r"mem", re.I)),
    ("error", re.compile(r"err|fail|5xx|4xx", re.I)),
    ("workload", re.compile(r"workload|load|request|qps|rps|throughput|count", re.I)),
    ("disk", re.compile(r"disk|fs_|_fs|io", re.I)),
    ("net", re.compile(r"net|socket|tcp|receive|transmit|rx|tx|packet", re.I)),
]

_P50_P99 = re.compile(r"(latency-50|latency-99|lat_50|lat_99)$", re.I)


def split_column(col: str) -> tuple[str, str]:
    """``"ts-order-service_cpu"`` -> ``("ts-order-service", "cpu")``."""
    if "_" not in col:
        return col, ""
    service, metric = col.split("_", 1)
    return service, metric


def metric_type(metric: str) -> str | None:
    """Map a raw metric name to one of METRIC_TYPES (None if unknown)."""
    for name, pat in _TYPE_PATTERNS:
        if pat.search(metric):
            return name
    return None


@dataclass
class ProcessedCase:
    case: Case
    time: np.ndarray                  # [T] unix seconds
    labels: np.ndarray                # [T] 0 normal / 1 anomalous
    wide: pd.DataFrame                # [T, M] scaled metrics (columns = raw metric names)
    services: list[str]               # S services present in this case
    tensor: np.ndarray                # [T, S, K] float32
    mask: np.ndarray                  # [S, K] bool, True where the channel exists
    unmapped: list[str] = field(default_factory=list)   # metrics with unknown type (kept in `wide`)
    dropped_constant: list[str] = field(default_factory=list)
    raw: pd.DataFrame | None = None   # [T, M] cleaned + cropped but UNSCALED values (for BARO)

    @property
    def inject_index(self) -> int:
        return int(np.argmax(self.labels == 1)) if self.labels.any() else len(self.labels)


def clean(df: pd.DataFrame, system: str, drop_latency_p50: bool = True) -> pd.DataFrame:
    """Step 1: RCAEval-consistent cleaning."""
    df = df.copy()
    if "time.1" in df.columns:                       # repeated header in some RE1-OB cases
        df = df.drop(columns=["time.1"])
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    df["time"] = df["time"].astype("int64")
    df = df.sort_values("time").drop_duplicates("time", keep="last")

    if drop_latency_p50:
        df = df.loc[:, [c for c in df.columns if c == "time" or not _P50_P99.search(c)]]

    if system == "train-ticket":                     # RCAEval keeps only ts-* services for TT
        ts_cols = [c for c in df.columns if c.startswith("ts-")]
        if ts_cols:
            df = df[["time", *ts_cols]]

    value_cols = [c for c in df.columns if c != "time"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    df[value_cols] = df[value_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return df.reset_index(drop=True)


def crop_and_resample(
    df: pd.DataFrame, inject_time: int, minutes_before: int, minutes_after: int, step: int = 1
) -> pd.DataFrame:
    """Steps 2-3: crop around the injection and put on a regular ``step``-second grid."""
    start = inject_time - minutes_before * 60
    end = inject_time + minutes_after * 60
    df = df[(df["time"] >= start) & (df["time"] < end)]
    if df.empty:
        raise ValueError("No samples inside the analysis window")
    grid = np.arange(start, end, step, dtype=np.int64)
    out = df.set_index("time").sort_index()
    # bin each sample to its grid slot, average within the slot, then fill gaps
    out.index = ((out.index - start) // step) * step + start
    out = out.groupby(level=0).mean().reindex(grid).ffill().bfill().fillna(0.0)
    out.index.name = "time"
    return out.reset_index()


def point_labels(time: np.ndarray, inject_time: int) -> np.ndarray:
    """Step 4: agreed labelling scheme."""
    return (time >= inject_time).astype(np.int8)


def normalise(
    values: pd.DataFrame, labels: np.ndarray, min_std: float = 1e-8, clip_z: float = 1e6,
    transform: str = "slog",
) -> tuple[pd.DataFrame, list[str]]:
    """Step 5: z-score with statistics from the normal period only.

    Columns that are constant across the WHOLE window carry no information and
    are dropped. Columns that are constant only in the normal period (e.g. an
    error counter that is 0 until the fault) are kept: their scale falls back to
    a small floor and the result is clipped, so the jump is preserved but cannot
    explode.
    """
    whole_std = values.std(axis=0, ddof=0)
    constant = whole_std[whole_std <= min_std].index.tolist()
    values = values.drop(columns=constant)

    normal = values[labels == 0]
    if len(normal) < 2:
        raise ValueError("Need at least 2 normal samples to fit the scaler")
    mu = normal.mean(axis=0)
    sd = normal.std(axis=0, ddof=0)
    floor = np.maximum(1e-3 * mu.abs(), 1e-6)
    sd = np.maximum(sd, floor)
    z = ((values - mu) / sd).clip(-clip_z, clip_z)
    if transform == "slog":
        z = np.sign(z) * np.log1p(np.abs(z))
    return z.astype("float32"), constant


def to_service_tensor(z: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Step 6: [T, M] -> [T, S, K] by averaging metrics of the same service and type."""
    groups: dict[tuple[str, str], list[str]] = {}
    unmapped: list[str] = []
    for col in z.columns:
        svc, metric = split_column(col)
        mtype = metric_type(metric)
        if mtype is None:
            unmapped.append(col)
            continue
        groups.setdefault((svc, mtype), []).append(col)

    services = sorted({s for s, _ in groups})
    s_idx = {s: i for i, s in enumerate(services)}
    k_idx = {k: i for i, k in enumerate(METRIC_TYPES)}
    tensor = np.zeros((len(z), len(services), len(METRIC_TYPES)), dtype=np.float32)
    mask = np.zeros((len(services), len(METRIC_TYPES)), dtype=bool)
    for (svc, mtype), cols in groups.items():
        tensor[:, s_idx[svc], k_idx[mtype]] = z[cols].to_numpy().mean(axis=1)
        mask[s_idx[svc], k_idx[mtype]] = True
    return services, tensor, mask, unmapped


def process_case(case: Case, cfg: dict) -> ProcessedCase:
    """Run steps 1-6 for one case using the ``preprocessing`` config block."""
    p = cfg["preprocessing"]
    raw = read_metrics(case)
    df = clean(raw, case.system, drop_latency_p50=p.get("drop_latency_p50", True))
    df = crop_and_resample(
        df, case.inject_time, p["minutes_before"], p["minutes_after"], p.get("resample_seconds", 1)
    )
    time = df["time"].to_numpy()
    labels = point_labels(time, case.inject_time)
    z, constant = normalise(
        df.drop(columns=["time"]), labels, p.get("min_std", 1e-8), p.get("clip_z", 1e6),
        p.get("transform", "slog"),
    )
    services, tensor, mask, unmapped = to_service_tensor(z)
    return ProcessedCase(
        case=case,
        time=time,
        labels=labels,
        wide=z,
        raw=df.drop(columns=["time"]).astype("float32"),
        services=services,
        tensor=tensor,
        mask=mask,
        unmapped=unmapped,
        dropped_constant=constant,
    )


def align_services(pc: ProcessedCase, vocab: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Re-index a case's tensor to a fixed per-system service vocabulary.

    Services missing from the case get zeros and mask=False, so every case of a
    system has the same shape [T, len(vocab), K].
    """
    T, _, K = pc.tensor.shape
    out = np.zeros((T, len(vocab), K), dtype=np.float32)
    mask = np.zeros((len(vocab), K), dtype=bool)
    pos = {s: i for i, s in enumerate(pc.services)}
    for j, svc in enumerate(vocab):
        if svc in pos:
            out[:, j] = pc.tensor[:, pos[svc]]
            mask[j] = pc.mask[pos[svc]]
    return out, mask


def sliding_windows(
    x: np.ndarray, labels: np.ndarray, length: int, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut [T, ...] into windows [N, length, ...].

    Returns (windows, window_labels, end_index). A window's label is the label
    of its LAST time step: in deployment a detector can only use the past, so it
    must raise the alarm for the newest point it has seen.
    """
    if len(x) < length:
        raise ValueError(f"Series of length {len(x)} is shorter than window {length}")
    ends = np.arange(length - 1, len(x), stride)
    wins = np.stack([x[e - length + 1 : e + 1] for e in ends])
    return wins, labels[ends], ends
