from archad.data.loader import discover_cases, read_inject_time


def test_discovers_all_synthetic_cases(raw_dir):
    cases = discover_cases(raw_dir)
    # 2 datasets x 3 root causes x 3 faults x 2 reps
    assert len(cases) == 36
    c = next(c for c in cases if c.dataset == "RE1-OB")
    assert c.system == "online-boutique"
    assert c.suite == "RE1"
    assert c.root_cause in {"cartservice", "paymentservice", "productcatalogservice"}
    assert c.traces_path is None


def test_dataset_filter_and_traces(raw_dir):
    re2 = discover_cases(raw_dir, ["RE2-OB"])
    assert len(re2) == 18
    assert all(c.traces_path for c in re2)


def test_inject_time_must_be_integer(tmp_path):
    (tmp_path / "inject_time.txt").write_text("not-a-number")
    import pytest

    with pytest.raises(ValueError):
        read_inject_time(tmp_path)
