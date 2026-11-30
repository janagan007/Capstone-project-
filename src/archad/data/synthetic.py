"""SYNTHETIC RCAEval-format data - FOR UNIT TESTS AND SMOKE RUNS ONLY.

Nothing generated here is real telemetry and no result produced from it may be
reported. It exists so the pipeline can be tested without downloading the
benchmark, and so tests run in CI. It mimics the Zenodo folder layout and the
column naming of RCAEval so the same loader code is exercised.

Fault model: the root-cause service shows a strong shift in the metric that
matches the fault type; callers of that service (upstream in the call graph)
show a weaker latency increase, imitating failure propagation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TOY_EDGES = [
    ("frontend", "cartservice"),
    ("frontend", "checkoutservice"),
    ("frontend", "productcatalogservice"),
    ("checkoutservice", "cartservice"),
    ("checkoutservice", "paymentservice"),
    ("checkoutservice", "productcatalogservice"),
]
TOY_SERVICES = sorted({s for e in TOY_EDGES for s in e})
FAULT_METRIC = {"cpu": "cpu", "mem": "mem", "delay": "latency-90", "loss": "latency-90", "disk": "cpu"}


def _series(rng, n, base, noise):
    return base + rng.normal(0, noise, n)


def make_case(
    rng: np.random.Generator, root: str, fault: str, start: int = 1_700_000_000,
    minutes: int = 24, inject_after_min: int = 12,
) -> tuple[pd.DataFrame, int]:
    n = minutes * 60
    t = np.arange(start, start + n)
    inject = start + inject_after_min * 60
    after = t >= inject
    cols = {"time": t}
    callers = {a for a, b in TOY_EDGES if b == root}
    for svc in TOY_SERVICES:
        cols[f"{svc}_cpu"] = _series(rng, n, 0.2, 0.02)
        cols[f"{svc}_mem"] = _series(rng, n, 200, 3)
        cols[f"{svc}_latency-50"] = _series(rng, n, 20, 1)
        cols[f"{svc}_latency-90"] = _series(rng, n, 40, 2)
        cols[f"{svc}_workload"] = _series(rng, n, 50, 3)
    m = FAULT_METRIC[fault]
    scale = {"cpu": 0.6, "mem": 150, "latency-90": 120}[m]
    cols[f"{root}_{m}"] = cols[f"{root}_{m}"] + after * scale
    for c in callers:                                   # propagation upstream
        cols[f"{c}_latency-90"] = cols[f"{c}_latency-90"] + after * 40
    df = pd.DataFrame(cols)
    # a few NaN / inf to exercise cleaning
    df.iloc[5, 1] = np.nan
    df.iloc[7, 2] = np.inf
    return df, inject


def make_traces(rng: np.random.Generator, n_traces: int = 50) -> pd.DataFrame:
    """One span per call in TOY_EDGES; parent span = the caller's span."""
    rows = []
    for tr in range(n_traces):
        span_of = {"frontend": f"t{tr}-frontend"}
        rows.append([f"t{tr}", span_of["frontend"], "", "frontend"])
        # callers appear before callees in TOY_EDGES order for this toy graph
        for i, (caller, callee) in enumerate(TOY_EDGES):
            sid = f"t{tr}-{i}"
            rows.append([f"t{tr}", sid, span_of[caller], callee])
            span_of.setdefault(callee, sid)
    return pd.DataFrame(rows, columns=["traceID", "spanID", "parentSpanID", "serviceName"])


def write_synthetic_benchmark(
    out_dir: str | Path, datasets=("RE1-OB", "RE2-OB"), reps: int = 2, seed: int = 0,
    faults=("cpu", "mem", "delay"),
) -> Path:
    """Write a tiny fake benchmark in the Zenodo layout and return its root."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for ds in datasets:
        suite = ds.split("-")[0]
        for root in ("cartservice", "paymentservice", "productcatalogservice"):
            for fault in faults:
                for r in range(1, reps + 1):
                    case_dir = out_dir / suite / ds / f"{root}_{fault}" / str(r)
                    case_dir.mkdir(parents=True, exist_ok=True)
                    df, inject = make_case(rng, root, fault)
                    fname = "data.csv" if suite == "RE1" else "simple_metrics.csv"
                    df.to_csv(case_dir / fname, index=False)
                    (case_dir / "inject_time.txt").write_text(str(inject))
                    if suite == "RE2":
                        make_traces(rng).to_csv(case_dir / "traces.csv", index=False)
    (out_dir / "SYNTHETIC_DATA_DO_NOT_REPORT.txt").write_text(
        "This folder contains synthetic data generated for tests only.\n"
    )
    return out_dir
