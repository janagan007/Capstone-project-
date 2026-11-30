import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archad.data.synthetic import write_synthetic_benchmark
from archad.utils.config import load_config


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    """Tiny SYNTHETIC benchmark in the Zenodo layout (tests only)."""
    return write_synthetic_benchmark(tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs" / "default.yaml")
