# ADR 0003: Point labels from the injection time, case-level splits, normal-only scaling

- **Status:** Accepted (agreed with the student on 2026-11-29)
- **Date:** 2026-11-29

## Context
Every RCAEval case contains exactly one injected fault and an `inject_time`. Detection metrics (precision, recall, F1, time-to-detect) need per-time-step labels, and the evaluation must not leak test information.

## Decision
1. **Window:** 10 min before and 10 min after `inject_time`, matching RCAEval `main.py --length 20`.
2. **Labels:** `t < inject_time → 0`, `t ≥ inject_time → 1`. A sliding window takes the label of its *last* step (a detector can only use the past).
3. **Time-to-detect:** seconds from `inject_time` to the first alarm at or after it.
4. **Splits:** 60/20/20 by failure case, stratified by system × fault, seed 42. RE2 is test-only (generalisation). Leave-one-system-out is a separate experiment.
5. **Scaling:** z-score statistics are fitted on the normal (pre-fault) part of each case only.
6. Point-adjusted F1 is **not** reported (it inflates scores).

## Consequences
- Labels assume the fault takes effect immediately; slow-onset faults (e.g. memory leaks) will look like late detections. This is discussed as a threat to validity.
- Per-case normal-period scaling assumes a clean normal period before each fault (Milestone 1 assumption).

## Amendment (2026-11-30) — signed-log instead of hard clipping
The first run on the real data clipped z-scores at ±10. Faults push z far beyond 10 (EDA: mean |z| of the
root cause ≈ 9.6 after clipping), so many services tied at the clip value and magnitude-based root-cause
ranking broke ties arbitrarily (3-sigma AC@1 on Train Ticket fell to 0.08). Replaced the clip with a
signed-log transform `sign(z)·log(1+|z|)`: monotone (ranking preserved, no ties) and still compresses
inputs for the neural network. Values are bounded at ±1e6 only to avoid overflow. BARO, the published
reference, now runs on the unscaled values, as in the original method.
