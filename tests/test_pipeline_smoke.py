"""End-to-end smoke test: preprocess + EDA on the synthetic fixture."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preprocess_and_eda(raw_dir, tmp_path):
    pre = _load("preprocess", ROOT / "scripts" / "preprocess.py")
    out = tmp_path / "processed"
    assert pre.main(["--raw", str(raw_dir), "--out", str(out)]) == 0
    report = json.loads((out / "preprocess_report.json").read_text())
    assert report["synthetic"] is True and not report["failed"]
    assert report["graphs"]["online-boutique"]["source"].startswith("traces")

    from archad.eda import run

    md = run(out, tmp_path / "reports").read_text()
    assert "SYNTHETIC" in md
    assert (tmp_path / "reports" / "figures" / "06_example_case.png").exists()
