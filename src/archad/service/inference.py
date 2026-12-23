"""Turn a validated ScoreRequest into anomaly scores and a root-cause ranking.

Uses exactly the same preprocessing functions as training (clean -> regular
grid -> normal-period z-score -> service tensor), so there is no
training/serving skew. The first ``reference_seconds`` of the request are
treated as the known-normal reference period (the deployed equivalent of the
pre-fault period used in training).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..data.graph import adjacency
from ..data.preprocess import clean, normalise, to_service_tensor
from ..models.gnn import GraphDetector
from ..models.base import rank_services
from ..models.isolation_forest import IForestDetector
from ..models.lstm_ae import LSTMAEDetector
from ..models.threshold import ThreeSigma
from .schemas import ScoreRequest


class ModelRegistry:
    """Lazy, thread-safe loading of trained artefacts from a trusted local folder.

    joblib/pickle files are only ever loaded from the service's own artefact
    directory (written by our training script), never from user input.
    """

    def __init__(self, artifacts_dir: Path, final_dir: Path | None = None):
        self.root = Path(artifacts_dir)
        self.final = Path(final_dir) if final_dir else None
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()

    def systems(self) -> list[str]:
        d = self.root / "models"
        return sorted(p.name for p in d.iterdir() if (p / "meta.json").exists()) if d.exists() else []

    def get(self, system: str) -> dict:
        with self._lock:
            if system not in self._cache:
                mdir = self.root / "models" / system
                if not (mdir / "meta.json").exists():
                    raise KeyError(system)
                meta = json.loads((mdir / "meta.json").read_text())
                ifc = meta["config"]["isolation_forest"]
                iforest = IForestDetector(window=ifc["window"])
                iforest.model = joblib.load(mdir / "isolation_forest.joblib")
                models = {
                    "3-sigma": ThreeSigma(k=meta["config"]["three_sigma"]["k"]),
                    "isolation-forest": iforest,
                    "lstm-ae": LSTMAEDetector.load(mdir / "lstm_ae.pt"),
                }
                adj = None
                gnn_pt = self.final / "models" / system / "gnn.pt" if self.final else None
                graph_json = self.final / "graphs" / f"{system}.json" if self.final else None
                if gnn_pt and gnn_pt.exists() and graph_json.exists():
                    graph = json.loads(graph_json.read_text())
                    adj = adjacency(graph, meta["vocab"], undirected=True, self_loops=False)
                    models["gnn"] = GraphDetector.load(gnn_pt)
                    gmeta = json.loads((self.final / "gnn_meta.json").read_text())
                    meta = {**meta, "thresholds": {**meta["thresholds"], "gnn": gmeta[system]["gnn"]["threshold"]}}
                self._cache[system] = {"meta": meta, "models": models, "adjacency": adj}
            return self._cache[system]


def score_request(req: ScoreRequest, registry: ModelRegistry, reference_seconds: int) -> dict:
    entry = registry.get(req.system)
    if req.model not in entry["models"]:
        raise KeyError(req.model)
    meta, det = entry["meta"], entry["models"][req.model]
    vocab: list[str] = meta["vocab"]
    window = meta["config"]["lstm_ae"]["window"]

    df = pd.DataFrame({"time": req.time, **req.metrics})
    df = clean(df, req.system)
    # regular 1 s grid over the request range (same as training)
    grid = np.arange(df["time"].iloc[0], df["time"].iloc[-1] + 1, dtype=np.int64)
    df = df.set_index("time").reindex(grid).ffill().bfill().fillna(0.0)
    time = df.index.to_numpy()
    ref_end = time[0] + reference_seconds
    if np.sum(time < ref_end) < max(window, 30) or np.sum(time >= ref_end) < 1:
        raise ValueError(f"need more than {reference_seconds}s of data (reference period + data to score)")
    pseudo = (time >= ref_end).astype(np.int8)          # 0 = reference (normal) period
    z, _ = normalise(df, pseudo)
    services, tensor, mask, _ = to_service_tensor(z)

    x = np.zeros((len(time), len(vocab), tensor.shape[2]), dtype=np.float32)
    m = np.zeros((len(vocab), tensor.shape[2]), dtype=bool)
    pos = {s: i for i, s in enumerate(services)}
    for j, s in enumerate(vocab):
        if s in pos:
            x[:, j], m[j] = tensor[:, pos[s]], mask[pos[s]]
    present = [s for s in vocab if s in pos]
    if not present:
        raise ValueError("none of the submitted services are known for this system")

    scores, svc = det.score(x, m, entry["adjacency"]) if req.model == "gnn" else det.score(x, m)
    thr = float(meta["thresholds"][req.model])
    after_ref = time >= ref_end
    alarms = np.where(after_ref & (np.nan_to_num(scores, nan=-np.inf) >= thr))[0]
    first_alarm = int(time[alarms[0]]) if len(alarms) else None
    rca_from = req.inject_time or first_alarm
    ranking: list[dict] = []
    if rca_from is not None:
        sel = time >= rca_from
        idx = [vocab.index(s) for s in present]
        ranked = rank_services(svc[:, idx], sel, present)[: req.top_k]
        agg = np.nan_to_num(svc[sel][:, idx], nan=-np.inf).max(axis=0)
        val = dict(zip(present, agg))
        ranking = [{"service": s, "score": float(val[s])} for s in ranked]

    return {
        "system": req.system, "model": req.model, "threshold": thr,
        "time": time.tolist(),
        "scores": [None if not np.isfinite(v) else float(v) for v in scores],
        "alarm": first_alarm is not None, "first_alarm_time": first_alarm,
        "rca_from_time": rca_from, "root_causes": ranking,
        "services_scored": len(present),
        "unknown_services": sorted(set(services) - set(vocab))[:50],
    }
