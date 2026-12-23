"""Final experiments: architecture-aware GNN vs graph ablations vs Milestone 2 models.

    python -m archad.evaluation.run_final                       # everything (about 1.5 h on 2 CPU cores)
    python -m archad.evaluation.run_final --part insystem       # only the per-system comparison
    python -m archad.evaluation.run_final --part loso           # only leave-one-system-out
    python -m archad.evaluation.run_final --quick               # smoke test (1 epoch, 1 seed)

Requires: scripts/preprocess.py output and the Milestone 2 run (artifacts/m2),
whose per-case scores are reused so every model is compared on the same cases.

Experiments
  E1 in-system: per system, train on RE1-train normal data, threshold on RE1-val,
     test on RE1-test and RE2 (generalisation). GNN with the true graph, with no
     graph and with a shuffled graph; seeds 42, 7, 2026 for the first two.
  E2 leave-one-system-out (LOSO): train on two systems, test on all cases of the
     third (never seen). Only system-agnostic models can do this: GNN (true / no
     graph) and 3-sigma.
  E3 statistics: per-case rank of the true root cause; Wilcoxon signed-rank test
     (paired, two-sided) for GNN vs each other model, with the Holm correction.

Writes to artifacts/final/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from ..data.graph import adjacency  # noqa: E402
from ..models.base import rank_services  # noqa: E402
from ..models.gnn import GraphDetector  # noqa: E402
from ..models.threshold import ThreeSigma  # noqa: E402
from ..utils.config import load_config, resolve  # noqa: E402
from ..utils.logging import get_logger  # noqa: E402
from ..utils.seed import set_seed  # noqa: E402
from .metrics import best_threshold, detection_metrics, rca_metrics  # noqa: E402
from .run import hardware_info, load_case  # noqa: E402

log = get_logger("final")
M2_MODELS = ["3-sigma", "isolation-forest", "lstm-ae"]


def true_rank(ranking: list[str], answer: str) -> int:
    """1-based rank of the true root cause (len+1 if absent)."""
    return ranking.index(answer) + 1 if answer in ranking else len(ranking) + 1


def score_cases(det, ids, data, A=None):
    out = {}
    for cid in ids:
        d = data[cid]
        out[cid] = det.score(d["x"], d["mask"], A) if A is not None else det.score(d["x"], d["mask"])
    return out


def service_agg(svc: np.ndarray, labels: np.ndarray, idx: list[int]) -> np.ndarray:
    """Per-service score over the anomalous period (max), as in rank_services."""
    sel = np.nan_to_num(svc[labels.astype(bool)][:, idx], nan=-np.inf)
    return sel.max(axis=0)


def graph_rerank(agg: np.ndarray, present: list[str], A_dir: np.ndarray, beta: float) -> list[str]:
    """Architecture-aware root-cause ranking (post-hoc, works for any detector).

    Faults propagate UPSTREAM: a slow callee makes its callers slow too. A
    service whose callees are also anomalous is therefore more likely a victim
    than the cause, so its score is reduced by beta x (largest callee score):
        s'_i = s_i - beta * max_{j in callees(i)} s_j
    ``A_dir[i, j] = 1`` when service i calls service j. beta = 0 is the plain ranking.
    """
    a = np.where(np.isfinite(agg), agg, 0.0)
    callee = np.where(A_dir > 0, a[None, :], -np.inf).max(axis=1)
    callee = np.where(np.isfinite(callee), np.maximum(callee, 0.0), 0.0)
    adj = a - beta * callee
    order = np.argsort(-adj, kind="stable")
    return [present[i] for i in order]


BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def tune_beta(scored, ids, data, cases, A_full_dir) -> float:
    """Pick beta on VALIDATION cases (max Avg@5; ties -> smaller beta)."""
    best, best_b = -1.0, 0.0
    for b in BETAS:
        ranks, answers = [], []
        for c in ids:
            d = data[c]
            idx = [d["vocab"].index(x) for x in d["present"]]
            agg = service_agg(scored[c][1], d["labels"], idx)
            ranks.append(graph_rerank(agg, d["present"], A_full_dir[np.ix_(idx, idx)], b))
            answers.append(cases.loc[c]["root_cause"])
        v = rca_metrics(ranks, answers)["Avg@5"]
        if v > best + 1e-9:
            best, best_b = v, b
    return best_b


def evaluate(name, scored, ids, data, cases, thr, system, split, extra=None, rerank=None):
    """Detection + RCA rows and per-case ranks for one model on one split.

    rerank=(A_dir, beta) adds rows for the same model with architecture-aware ranking.
    """
    sc = {c: np.where(np.arange(len(scored[c][0])) >= 60, scored[c][0], np.nan) for c in ids}  # same steps for all
    det = detection_metrics([sc[c] for c in ids], [data[c]["labels"] for c in ids],
                            [data[c]["time"] for c in ids], thr)
    ranks, answers, per_case = [], [], []
    for c in ids:
        d, row = data[c], cases.loc[c]
        vocab = d["vocab"]
        idx = [vocab.index(s) for s in d["present"]]
        r = rank_services(scored[c][1][:, idx], d["labels"], d["present"])
        ranks.append(r)
        answers.append(row["root_cause"])
        per_case.append({"case_id": c, "system": system, "split": split, "model": name, "fault": row["fault"],
                         "rank": true_rank(r, row["root_cause"]), **(extra or {})})
    base = {"system": system, "split": split, "model": name, **(extra or {})}
    rca_rows = [{**base, **rca_metrics(ranks, answers)}]
    if rerank is not None:
        A_dir, beta = rerank
        r2 = []
        for c in ids:
            d = data[c]
            idx = [d["vocab"].index(x) for x in d["present"]]
            rr = graph_rerank(service_agg(scored[c][1], d["labels"], idx), d["present"], A_dir[np.ix_(idx, idx)], beta)
            r2.append(rr)
            per_case.append({"case_id": c, "system": system, "split": split, "model": f"{name}+graph-rca",
                             "fault": cases.loc[c]["fault"], "rank": true_rank(rr, cases.loc[c]["root_cause"]),
                             **(extra or {})})
        rca_rows.append({**base, "model": f"{name}+graph-rca", "beta": beta, **rca_metrics(r2, answers)})
    return {**base, **det}, rca_rows, per_case


def load_system(processed, cases, system, vocab):
    sub = cases[cases["system"] == system]
    data = {}
    for cid in sub["case_id"]:
        d = load_case(processed, cid, vocab)
        d["vocab"] = vocab
        data[cid] = d
    g = json.loads((processed / "graphs" / f"{system}.json").read_text())
    A = adjacency(g, vocab, undirected=True, self_loops=False)
    A_dir = adjacency(g, vocab, undirected=False, self_loops=False)
    return sub, data, A, A_dir


def gnn_kwargs(cfg, quick):
    k = dict(cfg["models"]["gnn"])
    k.pop("seeds", None)
    if quick:
        k.update(epochs=1, patience=1)
    return k


def load_m2_models(m2_dir: Path, system: str, meta: dict) -> dict:
    """Reload the trained Milestone 2 detectors (to score validation cases for beta tuning)."""
    import joblib

    from ..models.isolation_forest import IForestDetector
    from ..models.lstm_ae import LSTMAEDetector

    mdir = m2_dir / "models" / system
    iforest = IForestDetector(window=meta["config"]["isolation_forest"]["window"])
    iforest.model = joblib.load(mdir / "isolation_forest.joblib")          # our own artefact
    return {"3-sigma": ThreeSigma(), "isolation-forest": iforest,
            "lstm-ae": LSTMAEDetector.load(mdir / "lstm_ae.pt")}


def m2_scores(m2_dir: Path, system: str, cid: str):
    f = m2_dir / "scores" / system / f"{cid.replace('/', '__')}.npz"
    d = np.load(f, allow_pickle=False)
    return {m: (d[f"score__{m}"], d[f"svc__{m}"]) for m in M2_MODELS}


# ---------------------------------------------------------------------------- E1
def run_insystem(cfg, processed, cases, vocab_all, out, m2_dir, quick):
    seeds = [cfg["seed"]] if quick else cfg["models"]["gnn"]["seeds"]
    m2_meta = {}
    det_rows, rca_rows, ranks = [], [], []
    params = {}
    for system in sorted(cases.loc[cases["split"] == "train", "system"].unique()):
        vocab = vocab_all[system]
        sub, data, A, A_dir = load_system(processed, cases, system, vocab)
        sub = sub.set_index("case_id")
        split_ids = {s: sub.index[sub["split"] == s].tolist() for s in ("train", "val", "test", "generalisation")}
        log.info("[%s] %d services, %d edges", system, len(vocab), int(A.sum() // 2))
        (out / "graphs").mkdir(parents=True, exist_ok=True)                 # the API needs the graph
        (out / "graphs" / f"{system}.json").write_text((processed / "graphs" / f"{system}.json").read_text())
        tr = [(data[c]["x"][data[c]["labels"] == 0], data[c]["mask"], A) for c in split_ids["train"]]
        va = [(data[c]["x"][data[c]["labels"] == 0], data[c]["mask"], A) for c in split_ids["val"]]

        runs = [("true", s) for s in seeds] + [("none", s) for s in seeds] + [("shuffled", cfg["seed"])]
        for graph, seed in runs:
            t0 = time.time()
            det = GraphDetector(graph=graph, seed=seed, **gnn_kwargs(cfg, quick)).fit_graphs(tr, va)
            fit_s = time.time() - t0
            scored = score_cases(det, split_ids["val"] + split_ids["test"] + split_ids["generalisation"], data, A)
            thr = best_threshold([np.where(np.arange(len(scored[c][0])) >= 60, scored[c][0], np.nan)
                                  for c in split_ids["val"]], [data[c]["labels"] for c in split_ids["val"]])
            params[det.name] = det.n_parameters()
            beta = tune_beta(scored, split_ids["val"], data, sub, A_dir)
            for split in ("test", "generalisation"):
                d, r, pc = evaluate(det.name, scored, split_ids[split], data, sub, thr, system, split, {"seed": seed},
                                    rerank=(A_dir, beta))
                det_rows.append(d)
                rca_rows += r
                ranks += pc
            if seed == cfg["seed"]:
                mdir = out / "models" / system
                mdir.mkdir(parents=True, exist_ok=True)
                det.save(mdir / f"{det.name}.pt")
                m2_meta.setdefault(system, {})[det.name] = {"threshold": thr, "epochs": len(det.history),
                                                            "fit_seconds": round(fit_s, 1),
                                                            "parameters": det.n_parameters(),
                                                            "history": det.history}
                if graph == "true":
                    _plot_example(system, split_ids["test"][0], data, scored, thr, out / "figures")
            log.info("[%s] %s seed %d: %.0fs", system, det.name, seed, time.time() - t0)

        # Milestone 2 models on the same cases (scores saved by the M2 run, thresholds from its meta)
        meta = json.loads((m2_dir / "models" / system / "meta.json").read_text())
        m2_det = load_m2_models(m2_dir, system, meta)
        betas = {m: tune_beta(score_cases(m2_det[m], split_ids["val"], data), split_ids["val"], data, sub, A_dir)
                 for m in M2_MODELS}
        for split in ("test", "generalisation"):
            scored = {c: None for c in split_ids[split]}
            per_model = {c: m2_scores(m2_dir, system, c) for c in split_ids[split]}
            for m in M2_MODELS:
                for c in split_ids[split]:
                    scored[c] = per_model[c][m]
                d, r, pc = evaluate(m, dict(scored), split_ids[split], data, sub, meta["thresholds"][m],
                                    system, split, {"seed": cfg["seed"]}, rerank=(A_dir, betas[m]))
                det_rows.append(d)
                rca_rows += r
                ranks += pc
    (out / "gnn_meta.json").write_text(json.dumps(m2_meta, indent=2))
    return pd.DataFrame(det_rows), pd.DataFrame(rca_rows), pd.DataFrame(ranks), params


# ---------------------------------------------------------------------------- E2
def run_loso(cfg, processed, cases, vocab_all, out, quick):
    systems = sorted(cases.loc[cases["split"] == "train", "system"].unique())
    loaded = {s: load_system(processed, cases, s, vocab_all[s]) for s in systems}
    det_rows, rca_rows, ranks = [], [], []
    for held in systems:
        train_sys = [s for s in systems if s != held]
        tr, va, val_cases = [], [], []
        for s in train_sys:
            sub, data, A, _ = loaded[s]
            for c in sub.loc[sub["split"] == "train", "case_id"]:
                tr.append((data[c]["x"][data[c]["labels"] == 0], data[c]["mask"], A))
            for c in sub.loc[sub["split"] == "val", "case_id"]:
                va.append((data[c]["x"][data[c]["labels"] == 0], data[c]["mask"], A))
                val_cases.append((s, c))
        sub, data, A, _ = loaded[held]
        sub = sub.set_index("case_id")
        test_ids = sub.index[sub["dataset"].str.startswith("RE1")].tolist()      # all 125 RE1 cases, unseen
        gen_ids = sub.index[sub["split"] == "generalisation"].tolist()

        models = [("gnn", GraphDetector(graph="true", **gnn_kwargs(cfg, quick), seed=cfg["seed"])),
                  ("gnn-no-graph", GraphDetector(graph="none", **gnn_kwargs(cfg, quick), seed=cfg["seed"])),
                  ("3-sigma", ThreeSigma())]
        for name, det in models:
            t0 = time.time()
            if isinstance(det, GraphDetector):
                det.fit_graphs(tr, va)
                vsc = [det.score(loaded[s][1][c]["x"], loaded[s][1][c]["mask"], loaded[s][2])[0] for s, c in val_cases]
                scored = score_cases(det, test_ids + gen_ids, data, A)
            else:
                vsc = [det.score(loaded[s][1][c]["x"], loaded[s][1][c]["mask"])[0] for s, c in val_cases]
                scored = score_cases(det, test_ids + gen_ids, data)
            vsc = [np.where(np.arange(len(v)) >= 60, v, np.nan) for v in vsc]
            thr = best_threshold(vsc, [loaded[s][1][c]["labels"] for s, c in val_cases])
            for split, ids in (("unseen-RE1", test_ids), ("unseen-RE2", gen_ids)):
                d, r, pc = evaluate(name, scored, ids, data, sub, thr, held, split, {"trained_on": "+".join(train_sys)})
                det_rows.append(d)
                rca_rows += r
                ranks += pc
            log.info("[LOSO %s] %s %.0fs", held, name, time.time() - t0)
    return pd.DataFrame(det_rows), pd.DataFrame(rca_rows), pd.DataFrame(ranks)


# ---------------------------------------------------------------------------- E3
def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(pvals) - i) * pvals[j])
        adj[j] = min(1.0, running)
    return adj.tolist()


def significance(ranks: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests on the per-case rank of the true root cause.

    Family 1: GNN vs every other model.  Family 2: each model with vs without the
    architecture-aware re-ranking. Holm correction over all tests.
    """
    r = ranks[ranks["seed"] == seed] if "seed" in ranks else ranks
    pairs = []
    models = sorted(r["model"].unique())
    pairs += [("gnn", m) for m in models if m != "gnn" and not m.endswith("+graph-rca")]
    pairs += [(f"{m}+graph-rca", m) for m in models if f"{m}+graph-rca" in models]
    rows = []
    for split in ("test", "generalisation"):
        piv = r[r["split"] == split].pivot_table(index="case_id", columns="model", values="rank")
        for a_name, b_name in pairs:
            if a_name not in piv or b_name not in piv:
                continue
            a, b = piv[a_name], piv[b_name]
            diff = (a - b).dropna()
            p = wilcoxon(a, b, zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
            rows.append({"split": split, "comparison": f"{a_name} vs {b_name}", "cases": len(diff),
                         "first_better": int((diff < 0).sum()), "second_better": int((diff > 0).sum()),
                         "ties": int((diff == 0).sum()), "mean_rank_first": a.mean(), "mean_rank_second": b.mean(),
                         "p_value": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p_value"].tolist()) if len(df) else []
    return df


# ---------------------------------------------------------------------------- figures
def _plot_example(system, cid, data, scored, thr, figdir: Path):
    figdir.mkdir(parents=True, exist_ok=True)
    d = data[cid]
    t = d["time"] - d["time"][0]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.plot(t, scored[cid][0], lw=0.8, label="GNN score")
    ax.axhline(thr, color="orange", ls=":", label="threshold (val)")
    ax.axvline(t[np.argmax(d["labels"] == 1)], color="red", ls="--", label="fault injected")
    ax.set_title(f"GNN on {cid}")
    ax.set_xlabel("seconds")
    ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    plt.savefig(figdir / f"gnn_scores_{system}.png", dpi=150)
    plt.close()


def summary_figures(rca: pd.DataFrame, loso: pd.DataFrame | None, figdir: Path, seed: int):
    figdir.mkdir(parents=True, exist_ok=True)
    order = ["3-sigma", "isolation-forest", "lstm-ae", "gnn-no-graph", "gnn-shuffled-graph", "gnn"]
    r = rca[(rca["seed"] == seed)] if "seed" in rca else rca
    for split in ("test", "generalisation"):
        p = r[r["split"] == split].pivot_table(index="system", columns="model", values="Avg@5")
        p = p[[c for c in order if c in p.columns]]
        ax = p.plot(kind="bar", figsize=(9, 3.6), rot=0, title=f"Root-cause Avg@5 ({split})")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(figdir / f"final_avg5_{split}.png", dpi=150)
        plt.close()
    if loso is not None and len(loso):
        p = loso[loso["split"] == "unseen-RE1"].pivot_table(index="system", columns="model", values="Avg@5")
        ax = p.plot(kind="bar", figsize=(8, 3.4), rot=0, title="Leave-one-system-out: Avg@5 on the unseen system")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.savefig(figdir / "loso_avg5.png", dpi=150)
        plt.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--processed", default=None)
    ap.add_argument("--m2", default=None, help="Milestone 2 output folder (default artifacts/m2)")
    ap.add_argument("--out", default=None, help="default artifacts/final")
    ap.add_argument("--part", choices=["all", "insystem", "loso"], default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--systems", nargs="*", default=None, help="restrict to these systems (testing)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    processed = Path(a.processed) if a.processed else resolve(cfg["paths"]["processed"])
    art = resolve(cfg["paths"]["artifacts"])
    m2_dir = Path(a.m2) if a.m2 else art / "m2"
    out = Path(a.out) if a.out else art / "final"
    out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(processed / "cases.csv")
    if a.systems:
        cases = cases[cases["system"].isin(a.systems)]
    vocab = json.loads((processed / "vocab.json").read_text())
    t0 = time.time()

    if a.part in ("all", "insystem"):
        det, rca, ranks, params = run_insystem(cfg, processed, cases, vocab, out, m2_dir, a.quick)
        det.to_csv(out / "detection.csv", index=False)
        rca.to_csv(out / "rca.csv", index=False)
        ranks.to_csv(out / "ranks.csv", index=False)
        sig = significance(ranks, cfg["seed"])
        sig.to_csv(out / "significance.csv", index=False)
        (out / "parameters.json").write_text(json.dumps(params, indent=2))
    if a.part in ("all", "loso"):
        ldet, lrca, lranks = run_loso(cfg, processed, cases, vocab, out, a.quick)
        ldet.to_csv(out / "loso_detection.csv", index=False)
        lrca.to_csv(out / "loso_rca.csv", index=False)
        lranks.to_csv(out / "loso_ranks.csv", index=False)

    rca = pd.read_csv(out / "rca.csv") if (out / "rca.csv").exists() else None
    lrca = pd.read_csv(out / "loso_rca.csv") if (out / "loso_rca.csv").exists() else None
    if rca is not None:
        summary_figures(rca, lrca, out / "figures", cfg["seed"])
    info = {"seed": cfg["seed"], "quick": a.quick, "part": a.part, "minutes": round((time.time() - t0) / 60, 1),
            "hardware": hardware_info(), "gnn": cfg["models"]["gnn"]}
    (out / f"run_info_{a.part}.json").write_text(json.dumps(info, indent=2))
    log.info("Done in %.1f min -> %s", info["minutes"], out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
