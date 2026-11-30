"""Exploratory Data Analysis for the processed RCAEval cases.

    python -m archad.eda                 # after scripts/preprocess.py
    python -m archad.eda --processed data/processed --reports reports

Produces reports/eda_report.md and figures in reports/figures/:

  1. dataset_overview   cases per dataset x fault type, split sizes
  2. metric_inventory   metrics / services per system, type coverage, unmapped columns
  3. fault_signatures   mean |z| per metric type after injection, by fault type
                        (does each fault show up where we expect?)
  4. rootcause_vs_others  is the root-cause service more anomalous than the rest?
                        (motivates root-cause ranking by anomaly magnitude)
  5. propagation        anomaly of neighbours vs non-neighbours of the root cause
                        in the service graph (motivates the GNN)
  6. example_case       raw time series of one case around the injection
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data.graph import adjacency
from .data.preprocess import METRIC_TYPES
from .utils.config import load_config, resolve


def _load_case(processed: Path, case_id: str) -> dict:
    d = np.load(processed / "cases" / f"{case_id.replace('/', '__')}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def run(processed: Path, reports: Path) -> Path:
    figs = reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(processed / "cases.csv")
    report = json.loads((processed / "preprocess_report.json").read_text())
    md: list[str] = ["# Exploratory Data Analysis — RCAEval\n"]
    if report.get("synthetic"):
        md.append("> **WARNING: built from SYNTHETIC test data. Do not report these numbers.**\n")

    # 1. overview -----------------------------------------------------------
    pivot = cases.pivot_table(index="dataset", columns="fault", values="case_id", aggfunc="count", fill_value=0)
    md += ["## 1. Dataset overview\n", pivot.to_markdown(), "\n",
           "**Split sizes (by case):**\n", cases["split"].value_counts().to_frame().to_markdown(), "\n"]
    if report["failed"]:
        md += [f"\n{len(report['failed'])} case(s) failed preprocessing (see preprocess_report.json).\n"]
    ax = pivot.plot(kind="bar", stacked=True, figsize=(8, 4), title="Cases per dataset and fault type")
    ax.set_ylabel("cases")
    plt.tight_layout()
    plt.savefig(figs / "01_dataset_overview.png", dpi=150)
    plt.close()

    # 2. metric inventory + 3/4/5 need per-case tensors -----------------------
    rows, sig, rc_rows, prop_rows = [], [], [], []
    graphs = {p.stem: json.loads(p.read_text()) for p in (processed / "graphs").glob("*.json")}
    for _, c in cases.iterrows():
        d = _load_case(processed, c["case_id"])
        services = list(d["services"])
        x, lab, mask = d["tensor"], d["labels"], d["mask"]
        rows.append({"system": c["system"], "dataset": c["dataset"], "services": len(services),
                     "channels": int(mask.sum()), "unmapped": len(report["unmapped"].get(c["case_id"], []))})
        post = np.abs(x[lab == 1]).mean(axis=0)            # [S, K] mean |z| after injection
        # 3. fault signature: mean |z| of the ROOT CAUSE per metric type
        if c["root_cause"] in services:
            r = services.index(c["root_cause"])
            for k, t in enumerate(METRIC_TYPES):
                if mask[r, k]:
                    sig.append({"fault": c["fault"], "type": t, "abs_z": float(post[r, k])})
            # 4. root cause vs other services (max over channels)
            score = np.where(mask, post, 0).max(axis=1)
            rank = int((score > score[r]).sum()) + 1
            rc_rows.append({"system": c["system"], "fault": c["fault"], "rank_of_root_cause": rank,
                            "n_services": len(services)})
            # 5. propagation: neighbours vs non-neighbours of the root cause
            g = graphs.get(c["system"])
            if g and g["edges"]:
                A = adjacency(g, services, undirected=True, self_loops=False)
                nb = A[r] > 0
                others = ~nb
                others[r] = False
                if nb.any() and others.any():
                    prop_rows.append({"system": c["system"], "fault": c["fault"],
                                      "neighbours": float(score[nb].mean()),
                                      "non_neighbours": float(score[others].mean())})

    inv = pd.DataFrame(rows).drop(columns="system").groupby("dataset").agg(["min", "max"])
    inv.columns = [f"{a} ({b})" for a, b in inv.columns]
    md += ["## 2. Metric inventory\n", inv.to_markdown(), "\n"]
    unm = sorted({u for v in report["unmapped"].values() for u in v})
    md += [f"Metrics with no recognised type (kept for the Isolation Forest, excluded from the "
           f"service tensor): {len(unm)}. Examples: {', '.join(unm[:15]) or 'none'}\n"]

    if sig:
        s = pd.DataFrame(sig).pivot_table(index="fault", columns="type", values="abs_z", aggfunc="mean")
        md += ["## 3. Fault signatures (root-cause service, mean |slog z| after injection)\n", s.round(2).to_markdown(), "\n"]
        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(s.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(s.columns)), s.columns, rotation=45)
        ax.set_yticks(range(len(s.index)), s.index)
        fig.colorbar(im, label="mean |slog z|")
        ax.set_title("Fault signature of the root-cause service")
        plt.tight_layout()
        plt.savefig(figs / "03_fault_signatures.png", dpi=150)
        plt.close()

    if rc_rows:
        rc = pd.DataFrame(rc_rows)
        rc["top1"] = rc["rank_of_root_cause"] == 1
        rc["top3"] = rc["rank_of_root_cause"] <= 3
        t = rc.groupby(["system", "fault"])[["top1", "top3"]].mean().round(2)
        md += ["## 4. Is the root cause the most anomalous service? (naive magnitude ranking)\n",
               "This is a *diagnostic*, not a model result: it shows how hard each fault type is.\n\n",
               t.to_markdown(), "\n"]

    if prop_rows:
        pr = pd.DataFrame(prop_rows).groupby(["system", "fault"]).mean().round(2)
        md += ["## 5. Failure propagation along the service graph\n",
               "Mean anomaly score of services directly connected to the root cause vs. the rest. "
               "If neighbours are consistently higher, the graph carries useful signal for the GNN.\n\n",
               pr.to_markdown(), "\n"]

    # 6. example case ----------------------------------------------------------
    ex = cases.iloc[0]
    d = _load_case(processed, ex["case_id"])
    wide = pd.read_parquet(processed / "cases" / f"{ex['case_id'].replace('/', '__')}.parquet")
    cols = [c for c in wide.columns if c.startswith(ex["root_cause"] + "_")][:4]
    fig, ax = plt.subplots(figsize=(9, 4))
    t0 = d["time"] - d["time"][0]
    for c in cols:
        ax.plot(t0, wide[c], label=c, lw=0.8)
    inj = t0[np.argmax(d["labels"] == 1)]
    ax.axvline(inj, color="red", ls="--", label="fault injected")
    ax.set_xlabel("seconds")
    ax.set_ylabel("slog z-score (normal-period scaling)")
    ax.set_title(f"Example: {ex['case_id']}")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(figs / "06_example_case.png", dpi=150)
    plt.close()
    md += ["## 6. Example case\n", "![example](figures/06_example_case.png)\n"]

    out = reports / "eda_report.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--processed", default=None)
    ap.add_argument("--reports", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    processed = Path(a.processed) if a.processed else resolve(cfg["paths"]["processed"])
    reports = Path(a.reports) if a.reports else resolve(cfg["paths"]["reports"])
    print(f"EDA report written to {run(processed, reports)}")


if __name__ == "__main__":
    main()
