"""Build the processed dataset: cleaned cases, splits and service graphs.

    python scripts/preprocess.py                      # uses configs/default.yaml
    python scripts/preprocess.py --raw tests_tmp/raw  # e.g. the synthetic fixture

Outputs (all under paths.processed, git-ignored):
    cases.csv                one row per case + its split
    cases/<id>.npz           time, labels, service tensor, mask, services
    cases/<id>.parquet       z-scored wide metrics (for the Isolation Forest / EDA)
    graphs/<system>.json     service dependency graph and its source
    vocab.json               fixed service order per system (model node order)
    preprocess_report.json   dropped / unmapped columns, failures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from archad.data.graph import build_graph, coverage, save_graph
from archad.data.loader import cases_to_frame, discover_cases
from archad.data.preprocess import process_case
from archad.data.splits import stratified_case_split
from archad.utils.config import PROJECT_ROOT, load_config, resolve
from archad.utils.logging import get_logger
from archad.utils.seed import set_seed

log = get_logger("preprocess")


def portable_path(p):
    if not isinstance(p, str):
        return p
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def safe_name(case_id: str) -> str:
    return case_id.replace("/", "__")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw", default=None, help="override paths.raw_data")
    ap.add_argument("--out", default=None, help="override paths.processed")
    ap.add_argument("--resume", action="store_true",
                    help="skip cases already processed (safe to re-run after an interruption)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    raw = Path(args.raw) if args.raw else resolve(cfg["paths"]["raw_data"])
    out = Path(args.out) if args.out else resolve(cfg["paths"]["processed"])
    (out / "cases").mkdir(parents=True, exist_ok=True)

    wanted = cfg["datasets"]["main"] + cfg["datasets"]["generalisation"]
    cases = discover_cases(raw, wanted)
    if not cases:
        log.error("No cases found under %s. Run scripts/download_data.py first.", raw)
        return 1
    log.info("Found %d cases in %s", len(cases), sorted({c.dataset for c in cases}))

    report = {"failed": {}, "unmapped": {}, "dropped_constant": {},
              "synthetic": (raw / "SYNTHETIC_DATA_DO_NOT_REPORT.txt").exists()}
    services_by_system: dict[str, set] = {}
    ok_cases = []
    for i, c in enumerate(cases, 1):
        name = safe_name(c.case_id)
        meta_path = out / "cases" / f"{name}.json"
        if args.resume and meta_path.exists():                 # written last -> case is complete
            meta = json.loads(meta_path.read_text())
        else:
            try:
                pc = process_case(c, cfg)
            except Exception as e:  # noqa: BLE001  keep going; the failure is recorded in the report
                report["failed"][c.case_id] = str(e)
                log.warning("Skipping %s: %s", c.case_id, e)
                continue
            np.savez_compressed(
                out / "cases" / f"{name}.npz",
                time=pc.time, labels=pc.labels, tensor=pc.tensor, mask=pc.mask,
                services=np.array(pc.services),
            )
            pc.wide.assign(time=pc.time, label=pc.labels).to_parquet(out / "cases" / f"{name}.parquet")
            pc.raw.assign(time=pc.time, label=pc.labels).to_parquet(out / "cases" / f"{name}.raw.parquet")
            meta = {"services": pc.services, "unmapped": pc.unmapped, "dropped_constant": pc.dropped_constant}
            meta_path.write_text(json.dumps(meta))
            if i % 25 == 0:
                log.info("processed %d/%d", i, len(cases))
        report["unmapped"][c.case_id] = meta["unmapped"]
        report["dropped_constant"][c.case_id] = meta["dropped_constant"]
        services_by_system.setdefault(c.system, set()).update(meta["services"])
        ok_cases.append(c)

    df = cases_to_frame(ok_cases)
    # store paths relative to the project (portable between Windows and Docker)
    for col in ("metrics_path", "traces_path"):
        df[col] = df[col].map(portable_path)
    # Splits on the MAIN datasets only; generalisation sets are test-only.
    main_mask = df["dataset"].isin([d.upper() for d in cfg["datasets"]["main"]])
    df["split"] = "generalisation"
    if main_mask.any():
        s = cfg["splits"]
        split = stratified_case_split(
            df[main_mask], s["train"], s["val"], s["test"], tuple(s["stratify_by"]), cfg["seed"]
        )
        df.loc[main_mask, "split"] = df.loc[main_mask, "case_id"].map(split)
    df.to_csv(out / "cases.csv", index=False)

    vocab = {sys_: sorted(v) for sys_, v in services_by_system.items()}
    (out / "vocab.json").write_text(json.dumps(vocab, indent=2))

    g = cfg["graph"]
    report["graphs"] = {}
    for system, services in vocab.items():
        traces = [str(resolve(t)) for t in
                  df.loc[(df["system"] == system) & df["traces_path"].notna(), "traces_path"]]
        traces = traces[: g.get("max_trace_files", 3)]         # a few cases are enough for the topology
        graph = build_graph(system, g["sources"], traces, resolve(cfg["paths"]["topologies"]),
                            merge=g.get("merge_sources", False), aliases=g.get("aliases", {}))
        save_graph(graph, out / "graphs" / f"{system}.json")
        report["graphs"][system] = {"source": graph["source"], "edges": len(graph["edges"]),
                                    **coverage(graph, services)}
        log.info("Graph %s: source=%s edges=%d", system, graph["source"], len(graph["edges"]))

    (out / "preprocess_report.json").write_text(json.dumps(report, indent=2))
    log.info("Split sizes: %s", df["split"].value_counts().to_dict())
    log.info("Processed %d/%d cases -> %s", len(ok_cases), len(cases), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
