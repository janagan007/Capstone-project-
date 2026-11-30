"""Service dependency graphs.

Sources (priority set in configs/default.yaml -> graph.sources):

* traces : caller -> callee edges mined from RE2 ``traces.csv``. A span whose
           parent span belongs to a different service is a call between two
           services. Edge weight = number of such calls.
* static : ``configs/topologies/<system>.json`` built from each system's
           published architecture (needed for Sock Shop, which has no traces).
* none   : no edges - used for the "graph removed" ablation.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TRACE_COLS = ["traceID", "spanID", "parentSpanID", "serviceName"]


def edges_from_traces(trace_paths: list[str], chunksize: int = 500_000) -> Counter:
    """Count service->service calls across one or more traces.csv files.

    Files can be several GB, so they are streamed in chunks and only the four
    needed columns are read. Parent spans are resolved within each file (all
    spans of a case live in the same file).
    """
    calls: Counter = Counter()
    for path in trace_paths:
        span_service: dict[str, str] = {}
        child_rows: list[tuple[str, str]] = []
        for chunk in pd.read_csv(
            path, usecols=lambda c: c in TRACE_COLS, dtype=str, chunksize=chunksize
        ):
            missing = set(TRACE_COLS) - set(chunk.columns)
            if missing:
                raise ValueError(f"{path} is missing trace columns {missing}")
            chunk = chunk.dropna(subset=["spanID", "serviceName"])
            span_service.update(zip(chunk["spanID"], chunk["serviceName"]))
            has_parent = chunk["parentSpanID"].notna() & (chunk["parentSpanID"] != "")
            child_rows.extend(
                zip(chunk.loc[has_parent, "parentSpanID"], chunk.loc[has_parent, "serviceName"])
            )
        for parent_id, callee in child_rows:
            caller = span_service.get(parent_id)
            if caller and caller != callee:
                calls[(caller, callee)] += 1
    return calls


def load_static(system: str, topo_dir: str | Path) -> list[tuple[str, str]]:
    path = Path(topo_dir) / f"{system}.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [tuple(e[:2]) for e in data.get("edges", [])]


def build_graph(
    system: str,
    sources: list[str],
    trace_paths: list[str] | None = None,
    topo_dir: str | Path = "configs/topologies",
    min_calls: int = 1,
    merge: bool = False,
    aliases: dict[str, str] | None = None,
) -> dict:
    """Return {'system', 'source', 'edges': [[caller, callee, weight], ...]}.

    merge=False: the first source in ``sources`` that yields edges wins.
    merge=True : union of all sources (traces are sampled, so some real calls
                 never appear in them; the published architecture fills the gaps).
    ``aliases`` renames trace service names to metric service names
    (e.g. Online Boutique traces say "frontendservice", metrics say "frontend").
    """
    aliases = aliases or {}
    found: dict[str, list] = {}
    for src in sources:
        if src == "traces" and trace_paths:
            calls = edges_from_traces(trace_paths)
            merged: Counter = Counter()
            for (a, b), w in calls.items():
                a, b = aliases.get(a, a), aliases.get(b, b)
                if a != b:
                    merged[(a, b)] += w
            edges = [[a, b, int(w)] for (a, b), w in sorted(merged.items()) if w >= min_calls]
            if edges:
                found["traces"] = edges
        elif src == "static":
            edges = load_static(system, topo_dir)
            if edges:
                found["static"] = [[a, b, 1] for a, b in edges]
        elif src == "none":
            break
        if found and not merge:
            break
    if not found:
        return {"system": system, "source": "none", "edges": []}
    if not merge:
        (src, edges), = found.items()
        return {"system": system, "source": src, "edges": edges}
    union: dict[tuple[str, str], int] = {}
    for edges in found.values():
        for a, b, w in edges:
            union[(a, b)] = max(union.get((a, b), 0), w)
    return {"system": system, "source": "+".join(found), "edges": [[a, b, w] for (a, b), w in sorted(union.items())]}


def adjacency(
    graph: dict, services: list[str], undirected: bool = True, self_loops: bool = True
) -> np.ndarray:
    """Dense [S, S] adjacency aligned to ``services`` (the model's node order).

    Graph nodes that are not in ``services`` (e.g. databases without metrics)
    are ignored; services without edges become isolated nodes.
    """
    idx = {s: i for i, s in enumerate(services)}
    A = np.zeros((len(services), len(services)), dtype=np.float32)
    for caller, callee, *_ in graph.get("edges", []):
        if caller in idx and callee in idx:
            A[idx[caller], idx[callee]] = 1.0
            if undirected:
                A[idx[callee], idx[caller]] = 1.0
    if self_loops:
        np.fill_diagonal(A, 1.0)
    return A


def coverage(graph: dict, services: list[str]) -> dict:
    """How many metric-bearing services are connected in the graph (for EDA)."""
    nodes = {n for e in graph.get("edges", []) for n in e[:2]}
    connected = [s for s in services if s in nodes]
    return {
        "services": len(services),
        "connected": len(connected),
        "isolated": sorted(set(services) - nodes),
        "graph_only_nodes": sorted(nodes - set(services)),
    }


def save_graph(graph: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
