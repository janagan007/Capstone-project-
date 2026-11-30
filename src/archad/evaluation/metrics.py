"""Detection and root-cause evaluation metrics.

Detection (point labels, ADR 0003)
    precision / recall / F1 at a threshold chosen on the VALIDATION cases,
    AUROC and AUPRC (threshold-free), time-to-detect, false-alarm rate.
    Steps a windowed model cannot score (NaN) are excluded for every model alike
    by evaluating all models on the same steps (see `common_valid`).

Root cause (RCAEval protocol)
    AC@k  = fraction of cases whose true root-cause service is in the top-k
    Avg@k = mean of AC@1..AC@k
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def pooled(scores: list[np.ndarray], labels: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    s = np.concatenate(scores)
    y = np.concatenate(labels)
    ok = np.isfinite(s)
    return s[ok], y[ok]


def best_threshold(scores: list[np.ndarray], labels: list[np.ndarray], n_candidates: int = 200) -> float:
    """Threshold that maximises pooled F1 on the given (validation) cases."""
    s, y = pooled(scores, labels)
    cands = np.unique(np.quantile(s, np.linspace(0.5, 0.999, n_candidates)))
    best_t, best_f1 = cands[0], -1.0
    for t in cands:
        pred = s >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        fn = np.sum(~pred & (y == 1))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return float(best_t)


def time_to_detect(scores: np.ndarray, labels: np.ndarray, time: np.ndarray, threshold: float) -> float | None:
    """Seconds from the injection to the first alarm at/after it (None = missed)."""
    inj = int(np.argmax(labels == 1))
    after = np.where((np.nan_to_num(scores, nan=-np.inf) >= threshold) & (np.arange(len(scores)) >= inj))[0]
    return float(time[after[0]] - time[inj]) if len(after) else None


def detection_metrics(scores: list[np.ndarray], labels: list[np.ndarray], times: list[np.ndarray],
                      threshold: float) -> dict:
    s, y = pooled(scores, labels)
    pred = s >= threshold
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    ttd = [time_to_detect(sc, lb, tm, threshold) for sc, lb, tm in zip(scores, labels, times)]
    detected = [t for t in ttd if t is not None]
    early = [np.any(np.nan_to_num(sc, nan=-np.inf)[lb == 0] >= threshold) for sc, lb in zip(scores, labels)]
    return {
        "threshold": threshold,
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "false_alarm_rate": float(pred[y == 0].mean()) if (y == 0).any() else float("nan"),
        "cases": len(scores),
        "cases_detected": len(detected),
        "detection_rate": len(detected) / max(len(scores), 1),
        "ttd_median_s": float(np.median(detected)) if detected else float("nan"),
        "ttd_mean_s": float(np.mean(detected)) if detected else float("nan"),
        "cases_with_false_alarm_before_fault": int(np.sum(early)),
    }


def rca_metrics(rankings: list[list[str]], answers: list[str], ks=(1, 2, 3, 4, 5)) -> dict:
    out = {}
    for k in ks:
        out[f"AC@{k}"] = float(np.mean([a in r[:k] for r, a in zip(rankings, answers)])) if answers else float("nan")
    out["Avg@5"] = float(np.mean([out[f"AC@{k}"] for k in range(1, 6)]))
    out["cases"] = len(answers)
    return out


def common_valid(score_sets: dict[str, np.ndarray]) -> np.ndarray:
    """Boolean mask of time steps every model could score (fair comparison)."""
    masks = [np.isfinite(s) for s in score_sets.values()]
    return np.logical_and.reduce(masks)
