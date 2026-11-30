from archad.data.loader import cases_to_frame, discover_cases
from archad.data.splits import leave_one_system_out, stratified_case_split


def test_split_is_by_case_and_reproducible(raw_dir):
    df = cases_to_frame(discover_cases(raw_dir, ["RE1-OB"]))
    s1 = stratified_case_split(df, seed=42)
    s2 = stratified_case_split(df, seed=42)
    assert (s1 == s2).all()
    assert set(s1.index) == set(df["case_id"])         # every case in exactly one split
    assert set(s1.unique()) == {"train", "val", "test"}


def test_leave_one_system_out():
    import pandas as pd

    df = pd.DataFrame({"case_id": list("abcd"), "system": ["x", "x", "y", "y"]})
    folds = leave_one_system_out(df)
    assert folds["x"].tolist() == ["test", "test", "train", "train"]
