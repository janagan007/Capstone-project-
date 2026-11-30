import numpy as np
import pandas as pd

from archad.data.loader import discover_cases
from archad.data.preprocess import (
    METRIC_TYPES,
    align_services,
    clean,
    metric_type,
    normalise,
    process_case,
    sliding_windows,
    split_column,
)


def test_split_column_handles_hyphenated_services():
    assert split_column("ts-order-service_cpu") == ("ts-order-service", "cpu")
    assert split_column("carts_lat_90") == ("carts", "lat_90")


def test_metric_type_mapping():
    assert metric_type("cpu") == "cpu"
    assert metric_type("latency-90") == "latency"
    assert metric_type("lat_90") == "latency"
    assert metric_type("mem") == "mem"
    assert metric_type("workload") == "workload"
    assert metric_type("something_weird") is None


def test_clean_matches_rcaeval_rules():
    df = pd.DataFrame({"time": [3, 1, 2, 2], "time.1": [0, 0, 0, 0],
                       "a_latency-50": [1, 1, 1, 1], "a_latency-90": [1, np.inf, np.nan, 4]})
    out = clean(df, "online-boutique")
    assert "time.1" not in out and "a_latency-50" not in out
    assert out["time"].tolist() == [1, 2, 3]                # sorted, de-duplicated
    assert np.isfinite(out["a_latency-90"]).all()


def test_scaler_uses_normal_period_only():
    # normal ~ N(0,1), anomaly = +100: if the anomaly leaked into the scaler,
    # post-fault z-scores would be small.
    rng = np.random.default_rng(0)
    vals = pd.DataFrame({"s_cpu": np.r_[rng.normal(0, 1, 100), np.full(100, 100.0)]})
    labels = np.r_[np.zeros(100), np.ones(100)].astype(int)
    z, _ = normalise(vals, labels, clip_z=1e9, transform="none")
    assert z["s_cpu"][labels == 1].mean() > 50
    assert abs(z["s_cpu"][labels == 0].mean()) < 1e-5


def test_constant_columns_dropped_but_step_columns_kept():
    labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
    vals = pd.DataFrame({"s_cpu": np.ones(100), "s_error": np.r_[np.zeros(50), np.ones(50)]})
    z, dropped = normalise(vals, labels)
    assert dropped == ["s_cpu"]
    assert "s_error" in z and z["s_error"][labels == 1].min() > 0


def test_process_case_shapes_and_labels(raw_dir, cfg):
    case = discover_cases(raw_dir, ["RE1-OB"])[0]
    pc = process_case(case, cfg)
    T = (cfg["preprocessing"]["minutes_before"] + cfg["preprocessing"]["minutes_after"]) * 60
    assert pc.tensor.shape == (T, len(pc.services), len(METRIC_TYPES))
    assert pc.labels.sum() == cfg["preprocessing"]["minutes_after"] * 60
    assert pc.time[pc.inject_index] == case.inject_time
    assert np.isfinite(pc.tensor).all()


def test_align_services_pads_missing(raw_dir, cfg):
    pc = process_case(discover_cases(raw_dir, ["RE1-OB"])[0], cfg)
    vocab = ["zzz-missing"] + pc.services
    x, mask = align_services(pc, vocab)
    assert x.shape[1] == len(vocab)
    assert not mask[0].any() and (x[:, 0] == 0).all()


def test_window_label_is_last_step():
    x = np.arange(10)[:, None].astype(float)
    labels = np.r_[np.zeros(6), np.ones(4)].astype(int)
    w, wl, ends = sliding_windows(x, labels, length=3, stride=1)
    assert w.shape == (8, 3, 1)
    assert wl.tolist() == [labels[e] for e in ends]


def test_signed_log_keeps_order_without_ties():
    labels = np.r_[np.zeros(50), np.ones(50)].astype(int)
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 100)
    vals = pd.DataFrame({"a_cpu": base + labels * 50, "b_cpu": base + labels * 500})
    z, _ = normalise(vals, labels)                      # default: signed log
    post = z[labels == 1].mean()
    assert post["b_cpu"] > post["a_cpu"]                  # no saturation tie
    assert z.abs().max().max() < 20                       # inputs stay small
