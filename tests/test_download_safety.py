import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)


def test_zip_slip_is_blocked(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../../outside.txt", "x")
    with pytest.raises(RuntimeError):
        dd.safe_extract(evil, tmp_path / "target")
    assert not (tmp_path.parent / "outside.txt").exists()


def test_only_known_datasets_allowed():
    with pytest.raises(SystemExit):
        dd.main(["--datasets", "http://evil.example/x"])
