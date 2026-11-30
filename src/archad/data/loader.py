"""Discover and read RCAEval failure cases.

Supported on-disk layout (Zenodo record 14590730, used by RCAEval's main.py):

    <raw>/RE1/RE1-OB/<service>_<fault>/<rep>/data.csv          (RE1)
    <raw>/RE1/RE1-SS/<service>_<fault>/<rep>/simple_data.csv   (RE1-SS / RE1-TT also)
    <raw>/RE2/RE2-OB/<service>_<fault>/<rep>/simple_metrics.csv
    <raw>/RE2/RE2-OB/<service>_<fault>/<rep>/traces.csv        (OB and TT only)
    .../inject_time.txt                                          (unix seconds)

The root-cause service and the fault type are encoded in the folder name
``<service>_<fault>``. Service names use hyphens, never underscores, so a single
split on "_" is safe (same convention as RCAEval.benchmark.datasets.case_labels).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

# Preference order for the metrics file inside a case folder.
# RCAEval: "simple_data.csv ... is the benchmark's input, so it wins where it exists".
METRIC_FILES = ("simple_data.csv", "data.csv", "simple_metrics.csv")

SYSTEMS = {"OB": "online-boutique", "SS": "sock-shop", "TT": "train-ticket"}
_DATASET_RE = re.compile(r"^(RE[123])-(OB|SS|TT)$", re.IGNORECASE)


@dataclass(frozen=True)
class Case:
    """One labelled failure case (one fault injection)."""

    case_id: str          # e.g. "RE1-OB/adservice_cpu/1"
    dataset: str          # e.g. "RE1-OB"
    suite: str            # "RE1" | "RE2" | "RE3"
    system: str           # "online-boutique" | "sock-shop" | "train-ticket"
    root_cause: str       # ground-truth root-cause service
    fault: str            # cpu | mem | disk | delay | loss | socket | f1..f5
    rep: str              # repetition id
    metrics_path: str
    inject_time: int      # unix seconds
    traces_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _dataset_of(path: Path) -> tuple[str, str, str]:
    """Return (dataset, suite, system) from any ancestor folder named like RE1-OB."""
    for part in reversed(path.parts):
        m = _DATASET_RE.match(part)
        if m:
            suite, sys_code = m.group(1).upper(), m.group(2).upper()
            return f"{suite}-{sys_code}", suite, SYSTEMS[sys_code]
    raise ValueError(f"Cannot infer dataset (e.g. RE1-OB) from path: {path}")


def read_inject_time(case_dir: Path) -> int:
    """Read the fault injection timestamp written by the benchmark."""
    txt = case_dir / "inject_time.txt"
    if not txt.exists():
        raise FileNotFoundError(f"Missing inject_time.txt in {case_dir}")
    first = txt.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if not first.lstrip("-").isdigit():
        raise ValueError(f"inject_time.txt in {case_dir} is not an integer: {first!r}")
    return int(first)


def discover_cases(raw_root: str | Path, datasets: list[str] | None = None) -> list[Case]:
    """Find every failure case below ``raw_root``.

    Args:
        raw_root: folder that download_data.py extracted into.
        datasets: optional filter, e.g. ["RE1-OB", "RE1-SS"].
    """
    raw_root = Path(raw_root)
    wanted = {d.upper() for d in datasets} if datasets else None

    case_dirs: dict[Path, Path] = {}
    for name in METRIC_FILES:
        for f in raw_root.rglob(name):
            # keep the highest-priority file per case folder
            case_dirs.setdefault(f.parent, f)

    cases: list[Case] = []
    for case_dir, metrics in sorted(case_dirs.items()):
        try:
            dataset, suite, system = _dataset_of(case_dir)
        except ValueError:
            continue
        if wanted and dataset not in wanted:
            continue
        label_dir = case_dir.parent.name            # "<service>_<fault>[_<batch>]"
        parts = label_dir.split("_")
        if len(parts) < 2:
            continue
        service, fault, *batch = parts
        rep = "-".join(batch + [case_dir.name])
        traces = case_dir / "traces.csv"
        cases.append(
            Case(
                case_id=f"{dataset}/{service}_{fault}/{rep}",
                dataset=dataset,
                suite=suite,
                system=system,
                root_cause=service,
                fault=fault.lower(),
                rep=rep,
                metrics_path=str(metrics),
                inject_time=read_inject_time(case_dir),
                traces_path=str(traces) if traces.exists() else None,
            )
        )
    return cases


def read_metrics(case: Case) -> pd.DataFrame:
    """Read the raw wide metrics table: a ``time`` column + one column per metric."""
    df = pd.read_csv(case.metrics_path)
    if "time" not in df.columns:
        raise ValueError(f"{case.metrics_path} has no 'time' column")
    return df


def cases_to_frame(cases: list[Case]) -> pd.DataFrame:
    """Case index as a DataFrame (handy for EDA and splitting)."""
    return pd.DataFrame([c.to_dict() for c in cases])
