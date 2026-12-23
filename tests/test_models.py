import numpy as np

from archad.evaluation.metrics import best_threshold, detection_metrics, rca_metrics, time_to_detect
from archad.models.base import rank_services
from archad.models.isolation_forest import IForestDetector, window_features
from archad.models.lstm_ae import LSTMAEDetector
from archad.models.threshold import ThreeSigma


def toy(T=400, S=3, K=2, fault_at=300, root=1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (T, S, K)).astype(np.float32)
    x[fault_at:, root, 0] += 8
    labels = (np.arange(T) >= fault_at).astype(int)
    return x, np.ones((S, K), bool), labels


def test_three_sigma_flags_fault_and_root_cause():
    x, m, y = toy()
    s, ss = ThreeSigma().score(x, m)
    assert s[y == 1].mean() > s[y == 0].mean()
    assert rank_services(ss, y, ["a", "b", "c"])[0] == "b"


def test_window_features_shape_and_values():
    x, m, _ = toy(T=100)
    f = window_features(x, m, 10)
    assert f.shape == (91, 4 * 3 * 2)
    np.testing.assert_allclose(f[0, :6], x[:10].reshape(10, -1).mean(0), atol=1e-5)


def test_iforest_scores_anomalies_higher():
    x, m, y = toy()
    det = IForestDetector(window=20, n_estimators=50).fit([(x[y == 0], m)])
    s, ss = det.score(x, m)
    assert np.isnan(s[:19]).all()
    assert np.nanmean(s[y == 1]) > np.nanmean(s[y == 0])


def test_lstm_ae_trains_saves_and_loads(tmp_path):
    x, m, y = toy()
    det = LSTMAEDetector(window=20, hidden=16, latent=8, epochs=3, patience=2, verbose=False)
    det.fit([(x[y == 0], m)], [(x[:150], m)])
    s, ss = det.score(x, m)
    assert ss.shape == (len(x), 3)
    assert np.nanmean(s[y == 1]) > np.nanmean(s[y == 0])
    assert det.n_parameters() < 1_000_000
    det.save(tmp_path / "m.pt")
    s2, _ = LSTMAEDetector.load(tmp_path / "m.pt").score(x, m)
    np.testing.assert_allclose(np.nan_to_num(s), np.nan_to_num(s2), rtol=1e-5)


def test_metrics():
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    s = y.astype(float)
    t = np.arange(100)
    thr = best_threshold([s], [y])
    m = detection_metrics([s], [y], [t], thr)
    assert m["f1"] == 1.0 and m["auroc"] == 1.0 and m["ttd_median_s"] == 0
    assert time_to_detect(np.zeros(100), y, t, 0.5) is None
    r = rca_metrics([["a", "b", "c"], ["b", "a", "c"]], ["a", "a"])
    assert r["AC@1"] == 0.5 and r["AC@2"] == 1.0


def test_baro_ranks_injected_service_first():
    import pandas as pd

    from archad.models.baro import baro_rank

    rng = np.random.default_rng(0)
    n = 200
    y = (np.arange(n) >= 100).astype(int)
    df = pd.DataFrame({"a_cpu": rng.normal(1, 0.1, n) + y * 5, "b_cpu": rng.normal(1, 0.1, n),
                       "c_mem": np.full(n, 5e8)})           # constant column is dropped, as in BARO
    assert baro_rank(df, y)[0] == "a"


def test_gnn_trains_scores_and_ablations_differ_only_in_graph(tmp_path):
    from archad.models.gnn import GraphDetector, normalised_adjacency, shuffled_adjacency

    x, m, y = toy(T=300, S=3, K=2, fault_at=220, root=1)
    A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    An = normalised_adjacency(A)
    assert np.allclose(An, An.T) and np.all(np.diag(An) > 0)
    Ash = shuffled_adjacency(A, 0)
    assert Ash.sum() == A.sum() and sorted(Ash.sum(0)) == sorted(A.sum(0))   # same degrees
    for graph in ("true", "none", "shuffled"):
        det = GraphDetector(graph=graph, window=20, hidden=8, epochs=2, patience=1, train_stride=5, verbose=False)
        det.fit_graphs([(x[y == 0], m, A)], [(x[:150], m, A)])
        s, ss = det.score(x, m, A)
        assert np.isnan(s[:20]).all() and ss.shape == (300, 3)
        assert np.nanmean(s[y == 1]) > np.nanmean(s[y == 0])
    det.save(tmp_path / "g.pt")
    s2, _ = GraphDetector.load(tmp_path / "g.pt", k=2).score(x, m, A)
    np.testing.assert_allclose(np.nan_to_num(s), np.nan_to_num(s2), rtol=1e-5)


def test_graph_rerank_demotes_callers_of_anomalous_services():
    from archad.evaluation.run_final import graph_rerank

    # a -> b (a calls b). b is the root cause; a is slightly more anomalous (victim).
    A_dir = np.array([[0, 1], [0, 0]], float)
    agg = np.array([5.0, 4.0])
    assert graph_rerank(agg, ["a", "b"], A_dir, 0.0) == ["a", "b"]
    assert graph_rerank(agg, ["a", "b"], A_dir, 0.5) == ["b", "a"]
