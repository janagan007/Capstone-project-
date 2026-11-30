"""Train and evaluate all Milestone 2 models on the processed cases.

    python -m archad.evaluation.run                   # all systems in datasets.main
    python -m archad.evaluation.run --systems online-boutique --quick

Per system:
  1. load the processed cases and align them to the system's service vocabulary
  2. fit each detector on the NORMAL (pre-fault) part of the TRAIN cases
     (LSTM-AE early-stops on the normal part of the VALIDATION cases)
  3. choose each detector's threshold on the VALIDATION cases (max F1)
  4. evaluate on TEST cases (RE1) and GENERALISATION cases (RE2, never seen)
  5. rank root-cause services; compare with BARO

Writes to paths.artifacts/<run_name>/:
  models/<system>/...        trained models, thresholds, vocab
  detection.csv, rca.csv, rca_by_fault.csv, run_info.json, results.md
  figures/*.png
  scores/<system>/<case>.npz test-case scores (used by the demo dashboard)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..data.preprocess import METRIC_TYPES  # noqa: E402
from ..models.base import rank_services  # noqa: E402
from ..models.baro import baro_rank  # noqa: E402
from ..models.isolation_forest import IForestDetector  # noqa: E402
from ..models.lstm_ae import LSTMAEDetector  # noqa: E402
from ..models.threshold import ThreeSigma  # noqa: E402
from ..utils.config import load_config, resolve  # noqa: E402
from ..utils.logging import get_logger  # noqa: E402
from ..utils.seed import set_seed  # noqa: E402
from .metrics import best_threshold, common_valid, detection_metrics, rca_metrics  # noqa: E402

log = get_logger("evaluate")


def load_case(processed: Path, case_id: str, vocab: list[str]) -> dict:
    name = case_id.replace("/", "__")
    d = np.load(processed / "cases" / f"{name}.npz", allow_pickle=False)
    services = list(d["services"])
    T, _, K = d["tensor"].shape
    x = np.zeros((T, len(vocab), K), dtype=np.float32)
    m = np.zeros((len(vocab), K), dtype=bool)
    pos = {s: i for i, s in enumerate(services)}
    for j, s in enumerate(vocab):
        if s in pos:
            x[:, j] = d["tensor"][:, pos[s]]
            m[j] = d["mask"][pos[s]]
    return {"x": x, "mask": m, "labels": d["labels"], "time": d["time"],
            "present": [s for s in vocab if s in pos]}


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import psutil  # optional

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    return info


def build_models(cfg: dict, seed: int, quick: bool) -> dict:
    m = cfg["models"]
    lstm_cfg = dict(m["lstm_ae"])
    if quick:                                                  # smoke runs only
        lstm_cfg.update(epochs=2, patience=1)
    return {
        "3-sigma": ThreeSigma(k=m["three_sigma"]["k"]),
        "isolation-forest": IForestDetector(seed=seed, **m["isolation_forest"]),
        "lstm-ae": LSTMAEDetector(seed=seed, **lstm_cfg),
    }


def evaluate_system(system: str, cases: pd.DataFrame, vocab: list[str], cfg: dict, processed: Path,
                    out: Path, quick: bool) -> tuple[list, list, list]:
    seed = cfg["seed"]
    data = {cid: load_case(processed, cid, vocab) for cid in cases["case_id"]}
    by_split = {s: cases.loc[cases["split"] == s, "case_id"].tolist()
                for s in ("train", "val", "test", "generalisation")}
    log.info("[%s] services=%d  train=%d val=%d test=%d generalisation=%d", system, len(vocab),
             *(len(by_split[s]) for s in ("train", "val", "test", "generalisation")))

    def normal(ids):
        return [(data[c]["x"][data[c]["labels"] == 0], data[c]["mask"]) for c in ids]

    models = build_models(cfg, seed, quick)
    model_dir = out / "models" / system
    model_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, det in models.items():
        t0 = time.time()
        det.fit(normal(by_split["train"]), normal(by_split["val"]))
        info[name] = {"fit_seconds": round(time.time() - t0, 1)}
        log.info("[%s] fitted %s in %.1fs", system, name, time.time() - t0)

    # score every non-train case with every model ------------------------------
    eval_ids = by_split["val"] + by_split["test"] + by_split["generalisation"]
    scores = {name: {} for name in models}
    svc_scores = {name: {} for name in models}
    for cid in eval_ids:
        d = data[cid]
        for name, det in models.items():
            s, ss = det.score(d["x"], d["mask"])
            scores[name][cid], svc_scores[name][cid] = s, ss
        valid = common_valid({n: scores[n][cid] for n in models})   # same steps for all models
        for name in models:
            scores[name][cid] = np.where(valid, scores[name][cid], np.nan)

    # thresholds on validation --------------------------------------------------
    thresholds = {n: best_threshold([scores[n][c] for c in by_split["val"]],
                                    [data[c]["labels"] for c in by_split["val"]]) for n in models}

    det_rows, rca_rows, fault_rows = [], [], []
    for split in ("test", "generalisation"):
        ids = by_split[split]
        if not ids:
            continue
        for name in models:
            m = detection_metrics([scores[name][c] for c in ids], [data[c]["labels"] for c in ids],
                                  [data[c]["time"] for c in ids], thresholds[name])
            det_rows.append({"system": system, "split": split, "model": name, **m})

        rankings = {name: [] for name in [*models, "BARO (reference)"]}
        answers, faults = [], []
        for cid in ids:
            d, row = data[cid], cases.set_index("case_id").loc[cid]
            present_idx = [vocab.index(s) for s in d["present"]]
            for name in models:
                ss = svc_scores[name][cid][:, present_idx]
                rankings[name].append(rank_services(ss, d["labels"], d["present"]))
            # BARO runs on the unscaled values, as in the original method
            wide = pd.read_parquet(processed / "cases" / f"{cid.replace('/', '__')}.raw.parquet")
            rankings["BARO (reference)"].append(
                baro_rank(wide.drop(columns=["time", "label"]), wide["label"].to_numpy()))
            answers.append(row["root_cause"])
            faults.append(row["fault"])
        for name, ranks in rankings.items():
            rca_rows.append({"system": system, "split": split, "model": name, **rca_metrics(ranks, answers)})
            for f in sorted(set(faults)):
                sel = [i for i, x in enumerate(faults) if x == f]
                r = rca_metrics([ranks[i] for i in sel], [answers[i] for i in sel])
                fault_rows.append({"system": system, "split": split, "model": name, "fault": f,
                                   "AC@1": r["AC@1"], "AC@3": r["AC@3"], "Avg@5": r["Avg@5"], "cases": r["cases"]})

    # persist models, thresholds and test scores (for the dashboard) -----------
    joblib.dump(models["isolation-forest"].model, model_dir / "isolation_forest.joblib")
    models["lstm-ae"].save(model_dir / "lstm_ae.pt")
    meta = {"system": system, "vocab": vocab, "thresholds": thresholds,
            "metric_types": list(METRIC_TYPES),
            "lstm_ae_parameters": models["lstm-ae"].n_parameters(),
            "lstm_ae_history": models["lstm-ae"].history, "fit": info,
            "config": {"isolation_forest": cfg["models"]["isolation_forest"],
                       "lstm_ae": cfg["models"]["lstm_ae"], "three_sigma": cfg["models"]["three_sigma"]}}
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    sdir = out / "scores" / system
    sdir.mkdir(parents=True, exist_ok=True)
    for cid in by_split["test"] + by_split["generalisation"]:
        np.savez_compressed(sdir / f"{cid.replace('/', '__')}.npz",
                            labels=data[cid]["labels"], time=data[cid]["time"],
                            **{f"score__{n}": scores[n][cid] for n in models},
                            **{f"svc__{n}": svc_scores[n][cid] for n in models},
                            vocab=np.array(vocab))
    _plot_example(system, by_split["test"], data, scores, thresholds, out / "figures")
    _plot_history(system, models["lstm-ae"].history, out / "figures")
    return det_rows, rca_rows, fault_rows


def _plot_example(system, test_ids, data, scores, thresholds, figdir: Path):
    if not test_ids:
        return
    figdir.mkdir(parents=True, exist_ok=True)
    cid = test_ids[0]
    d = data[cid]
    t = d["time"] - d["time"][0]
    fig, axes = plt.subplots(len(scores), 1, figsize=(10, 2.2 * len(scores)), sharex=True)
    for ax, (name, s) in zip(np.atleast_1d(axes), scores.items()):
        ax.plot(t, s[cid], lw=0.8, label=f"{name} score")
        ax.axhline(thresholds[name], color="orange", ls=":", label="threshold (val)")
        ax.axvline(t[np.argmax(d["labels"] == 1)], color="red", ls="--", label="fault injected")
        ax.set_ylabel(name, fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
    np.atleast_1d(axes)[-1].set_xlabel("seconds")
    fig.suptitle(f"{system}: {cid}")
    plt.tight_layout()
    plt.savefig(figdir / f"scores_{system}.png", dpi=150)
    plt.close()


def _plot_history(system, history, figdir: Path):
    if not history:
        return
    figdir.mkdir(parents=True, exist_ok=True)
    h = pd.DataFrame(history)
    ax = h.plot(x="epoch", y=["train_loss", "val_loss"], figsize=(5, 3), title=f"LSTM-AE loss — {system}")
    ax.set_ylabel("masked MSE")
    plt.tight_layout()
    plt.savefig(figdir / f"lstm_history_{system}.png", dpi=150)
    plt.close()


def _summary_figures(det: pd.DataFrame, rca: pd.DataFrame, figdir: Path):
    figdir.mkdir(parents=True, exist_ok=True)
    for split in det["split"].unique():
        p = det[det["split"] == split].pivot(index="system", columns="model", values="f1")
        ax = p.plot(kind="bar", figsize=(8, 3.5), title=f"Detection F1 ({split})", rot=0)
        ax.set_ylim(0, 1)
        ax.legend(title="model", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(figdir / f"f1_{split}.png", dpi=150)
        plt.close()
    for split in rca["split"].unique():
        p = rca[rca["split"] == split].pivot(index="system", columns="model", values="AC@3")
        ax = p.plot(kind="bar", figsize=(8, 3.5), title=f"Root-cause AC@3 ({split})", rot=0)
        ax.set_ylim(0, 1)
        ax.legend(title="model", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(figdir / f"ac3_{split}.png", dpi=150)
        plt.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--processed", default=None)
    ap.add_argument("--out", default=None, help="output folder (default artifacts/m2)")
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true", help="2 LSTM epochs - smoke test only")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    processed = Path(a.processed) if a.processed else resolve(cfg["paths"]["processed"])
    out = Path(a.out) if a.out else resolve(cfg["paths"]["artifacts"]) / "m2"
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((processed / "preprocess_report.json").read_text())

    cases = pd.read_csv(processed / "cases.csv")
    vocab = json.loads((processed / "vocab.json").read_text())
    systems = a.systems or sorted(cases.loc[cases["split"] != "generalisation", "system"].unique())

    t0 = time.time()
    det_rows, rca_rows, fault_rows = [], [], []
    for system in systems:
        sub = cases[cases["system"] == system]
        if (sub["split"] == "train").sum() == 0:
            log.warning("No training cases for %s - skipped", system)
            continue
        d, r, f = evaluate_system(system, sub, vocab[system], cfg, processed, out, a.quick)
        det_rows += d
        rca_rows += r
        fault_rows += f

    det, rca, byf = pd.DataFrame(det_rows), pd.DataFrame(rca_rows), pd.DataFrame(fault_rows)
    det.to_csv(out / "detection.csv", index=False)
    rca.to_csv(out / "rca.csv", index=False)
    byf.to_csv(out / "rca_by_fault.csv", index=False)
    _summary_figures(det, rca, out / "figures")

    run_info = {"seed": cfg["seed"], "quick": a.quick, "synthetic_data": report.get("synthetic", False),
                "systems": systems, "minutes": round((time.time() - t0) / 60, 2),
                "hardware": hardware_info(), "models": cfg["models"], "windows": cfg["windows"],
                "preprocessing": cfg["preprocessing"]}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))

    cols_d = ["system", "split", "model", "precision", "recall", "f1", "auroc", "auprc",
              "detection_rate", "ttd_median_s", "false_alarm_rate"]
    cols_r = ["system", "split", "model", "AC@1", "AC@3", "Avg@5", "cases"]
    md = ["# Milestone 2 results\n"]
    if run_info["synthetic_data"] or a.quick:
        md.append("> **WARNING: synthetic data and/or --quick run. Do not report these numbers.**\n")
    md += ["## Detection\n", det[cols_d].round(3).to_markdown(index=False), "\n",
           "## Root-cause localisation\n", rca[cols_r].round(3).to_markdown(index=False), "\n",
           f"\nRun time: {run_info['minutes']} min on {run_info['hardware'].get('processor')}\n"]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Results written to %s", out)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
