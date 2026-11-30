import numpy as np

from archad.data.graph import adjacency, build_graph, edges_from_traces, load_static
from archad.data.loader import discover_cases
from archad.data.synthetic import TOY_EDGES
from archad.utils.config import PROJECT_ROOT


def test_trace_edges_recover_toy_topology(raw_dir):
    paths = [c.traces_path for c in discover_cases(raw_dir, ["RE2-OB"])][:2]
    calls = edges_from_traces(paths)
    assert set(calls) == set(TOY_EDGES)


def test_static_topologies_exist():
    topo = PROJECT_ROOT / "configs" / "topologies"
    assert ("frontend", "checkoutservice") in load_static("online-boutique", topo)
    assert ("orders", "payment") in load_static("sock-shop", topo)


def test_fallback_order_and_ablation():
    topo = PROJECT_ROOT / "configs" / "topologies"
    g = build_graph("sock-shop", ["traces", "static"], trace_paths=None, topo_dir=topo)
    assert g["source"] == "static"
    g = build_graph("train-ticket", ["traces", "static"], trace_paths=None, topo_dir=topo)
    assert g["source"] == "none" and g["edges"] == []


def test_adjacency_alignment():
    g = {"edges": [["a", "b", 3], ["b", "db", 1]]}
    A = adjacency(g, ["a", "b", "c"])
    assert A.shape == (3, 3)
    assert A[0, 1] == A[1, 0] == 1               # undirected
    assert np.all(np.diag(A) == 1)               # self loops
    assert A[2].sum() == 1                       # 'c' isolated (self loop only)


def test_merge_and_aliases(tmp_path):
    import json

    (tmp_path / "toy.json").write_text(json.dumps({"edges": [["frontend", "cartservice"]]}))
    import pandas as pd

    tr = pd.DataFrame([["t", "s1", "", "frontendservice"], ["t", "s2", "s1", "paymentservice"]],
                      columns=["traceID", "spanID", "parentSpanID", "serviceName"])
    tr.to_csv(tmp_path / "traces.csv", index=False)
    g = build_graph("toy", ["traces", "static"], [str(tmp_path / "traces.csv")], tmp_path,
                    merge=True, aliases={"frontendservice": "frontend"})
    assert g["source"] == "traces+static"
    assert {(a, b) for a, b, _ in g["edges"]} == {("frontend", "cartservice"), ("frontend", "paymentservice")}
