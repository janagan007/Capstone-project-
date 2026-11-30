# ADR 0004: Baselines, LSTM autoencoder and evaluation protocol (Milestone 2)

- **Status:** Accepted
- **Date:** 2026-11-29

## Decision
| Model | Role | Trained on | Root-cause score |
|---|---|---|---|
| 3-sigma | Statistical baseline | nothing (z-scores already use each case's normal period) | max \|z\| per service |
| Isolation Forest | ML baseline | windows (60 s) from the normal period of TRAIN cases, per system | mean \|z\| per service (IF is not decomposable) |
| LSTM autoencoder | Improved, architecture-agnostic DL | same normal windows; early stopping on VAL normal windows | reconstruction error per service |
| BARO (re-implemented) | Published RCA reference | — | robust-scaled max per metric → service |

- **Unsupervised training on normal data only.** Faults are rare and diverse; a detector should not need labelled faults to be deployed.
- **One threshold rule for all models:** the threshold maximising pooled F1 on VALIDATION cases. The 3-sigma value k=3 is reported for reference but the tuned threshold is evaluated, so the comparison is about the score, not the threshold choice.
- **Same evaluated time steps for all models:** the first 59 s of each case cannot be scored by windowed models, so they are excluded for every model.
- **Metrics:** precision, recall, F1, AUROC, AUPRC, detection rate, median time-to-detect, false-alarm rate; AC@1, AC@3, Avg@5 for RCA (RCAEval protocol: ranking uses the period after the injection time).
- **Generalisation:** models trained on RE1 of a system are tested, unchanged, on RE2 of the same system.

## Consequences
- The LSTM-AE has one model per system (input size = services × 7). It cannot be applied to an unseen system; the GNN in Phase 3 addresses this.
- Threshold tuning on validation uses fault labels; this is standard practice but means the system is "weakly supervised" at the calibration step — stated in the report.
