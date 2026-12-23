# Architecture-Aware Anomaly Detection and Root-Cause Localisation in Microservice Systems

**CS5998 Capstone Project — MSc in Data Science & Artificial Intelligence, University of Moratuwa**
Student: Jeganathan Janagan (268461J) · Supervisor: Prof. Dulani Meedeniya

> **Research question.** Does an architecture-aware deep learning model (a graph neural network over the
> service dependency graph) detect failures and localise root causes more accurately than
> architecture-agnostic statistical, machine learning and deep learning methods?

| Scope | Choice |
|---|---|
| Problem type | Anomaly detection (primary), root-cause service ranking (secondary) |
| Data type | Multivariate time series + service dependency graph |
| Technique | Deep learning (LSTM autoencoder, GNN) with classical baselines (3-sigma, Isolation Forest) |
| System context | End-to-end pipeline → secured inference service → dashboard, plus comparative analysis |
| External LLMs | None |

Full definition: [`docs/milestones/Milestone1_Project_Definition.pdf`](docs/milestones/Milestone1_Project_Definition.pdf)

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | Repo scaffold, data download + checksums, preprocessing, splits, service graph, EDA | ✅ |
| 2 | Baselines (3-sigma, Isolation Forest), LSTM autoencoder, evaluation (F1, time-to-detect, AC@k), BARO reference | ✅ |
| 4 | Secured FastAPI service (API keys, RBAC, rate limiting), Streamlit dashboard, Docker Compose, C4 diagrams | ✅ (ahead of plan) |
| 3 | Graph forecasting network (GNN), no-graph and shuffled-graph ablations, graph-aware ranking, leave-one-system-out, Wilcoxon tests | ✅ |

## Repository layout

```
.streamlit/         dashboard hardening (no usage stats, minimal toolbar, XSRF on)
configs/            default.yaml (every setting that affects results) + topologies/ (static service graphs)
data/               (git-ignored) raw/, processed/, downloads/  — only checksums.json is committed
docker/             Dockerfile (API + dashboard image)            docker-compose.yml at the root
docs/               adr/ (design decisions), architecture/ (C4), api_inventory.md, data.md, demo_script.md, milestones/
notebooks/          01_eda.ipynb
scripts/            download_data.py, preprocess.py, create_api_key.py
src/archad/         data/, models/ (3-sigma, IF, LSTM-AE, GNN, BARO), evaluation/, service/ (FastAPI), dashboard/ (Streamlit), eda.py
tests/              pytest suite (runs on a small SYNTHETIC fixture, no download needed)
```

## Setup (Windows 10/11, Python 3.11, CPU)

```powershell
git clone https://github.com/janagan007/Capstone-project-.git
cd Capstone-project-
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
pytest                                 # should print "39 passed" (about 1 min)
```

## Reproduce Phase 1

```powershell
# 1. Download RE1 (~390 MB) and verify against Zenodo checksums
python scripts/download_data.py
# 2. Download RE2 for the generalisation test and the trace-based service graph (~4.2 GB)
python scripts/download_data.py --datasets RE2-OB RE2-SS RE2-TT
#    (or download the zips in a browser into data\downloads and run:  python scripts/download_data.py --offline
#     --datasets RE1-OB RE1-SS RE1-TT RE2-OB RE2-SS RE2-TT ; only the needed files are extracted, ~2 GB)
# 3. Clean, label, normalise, split, build graphs  -> data/processed/   (--resume continues after an interruption)
python scripts/preprocess.py
# 4. EDA report + figures                          -> reports/eda_report.md
python -m archad.eda
# (or open notebooks/01_eda.ipynb in JupyterLab)
```

## Reproduce Milestone 2 (models, evaluation, service)

```powershell
# 5. Train + evaluate 3-sigma, Isolation Forest, LSTM-AE (+ BARO for RCA)  -> artifacts/m2/
python -m archad.evaluation.run                 # add --systems online-boutique to run one system
# 6. Create API keys (each key is printed once - keep them safe)
python scripts/create_api_key.py --name me-admin --role admin
python scripts/create_api_key.py --name demo-operator --role operator
python scripts/create_api_key.py --name demo-viewer --role viewer
# 7a. Run with Docker Desktop
copy .env.example .env
docker compose up --build                       # API http://127.0.0.1:8000  dashboard http://127.0.0.1:8501
# 7b. ...or without Docker (two terminals)
uvicorn archad.service.app:app --host 127.0.0.1 --port 8000
streamlit run src/archad/dashboard/app.py
```

## Reproduce the final results (GNN, ablations, leave-one-system-out)

```powershell
python -m archad.evaluation.run_final            # about 2 h on 2 CPU cores -> artifacts/final/
python -m archad.evaluation.run_final --part insystem   # or only one experiment
python -m archad.evaluation.run_final --part loso
```

Outputs: `artifacts/final/rca.csv`, `detection.csv`, `ranks.csv`, `significance.csv`, `loso_*.csv`, `figures/`.

Milestone 2 outputs: `artifacts/m2/results.md` (tables), `detection.csv`, `rca.csv`, `rca_by_fault.csv`, `run_info.json` (hardware, seed, hyperparameters), `figures/`.

## Method summary (Phase 1)

1. **Clean** — same rules as RCAEval `main.py` (drop duplicate time header, keep p90 latency, inf→NaN, forward-fill, 0-fill), so results are comparable with published baselines.
2. **Crop** — 10 min before and 10 min after the fault injection, resampled to a 1 s grid.
3. **Label** — `t < inject_time → normal`, `t ≥ inject_time → anomalous` ([ADR 0003](docs/adr/0003-labelling-and-leakage-control.md)).
4. **Scale** — z-score fitted on the normal period of each case only (no leakage).
5. **Represent** — service tensor `[time, service, metric type]` shared by all models ([ADR 0002](docs/adr/0002-shared-service-tensor-representation.md)).
6. **Split** — 60/20/20 by failure case, stratified by system × fault, seed 42; RE2 is test-only.
7. **Graph** — caller→callee edges from RE2 traces; published-architecture fallback for Sock Shop.

## Reproducibility checklist (Appendix A) — tracked as the project progresses

- [x] Dependencies pinned (`requirements.txt`, `requirements-dev.txt`)
- [ ] Hardware recorded (fill in: CPU model, RAM, OS) — training is CPU-only; GNN optionally on Colab T4
- [x] Random seed fixed and reported (`seed: 42` in `configs/default.yaml`, `archad.utils.seed.set_seed`)
- [x] Data public (Zenodo 14590730) + checksums (`data/checksums.json`)
- [x] Splits defined (60/20/20 by case; RE2 test-only; leave-one-system-out)
- [x] Preprocessing fully described (above, `src/archad/data/preprocess.py`)
- [x] Hyperparameters (Milestone 2 models): `configs/default.yaml` → `models`; recorded per run in `artifacts/m2/run_info.json`
- [x] Architectures described: `src/archad/models/*.py` docstrings, ADR 0004 (GNN: Phase 3)

## Security by design (implemented progressively)

| Concern | Implemented | Notes |
|---|---|---|
| External calls / SSRF | Downloader contacts one fixed Zenodo record only; no user-supplied URLs; TLS verified; timeouts; size cap | API makes no outbound calls |
| Input validation | Dataset names allow-listed; `inject_time` validated; zip-slip blocked; `yaml.safe_load`; `np.load(allow_pickle=False)` | Pydantic schemas with bounds on every request |
| Sensitive data / secrets | `.gitignore` blocks `.env`, keys, data, models | Secrets via environment variables only |
| Access control | Hashed API keys + roles viewer / operator / admin | — |
| Rate limiting, session expiry, cache clearing | Per-key rate limits; dashboard 15-min idle timeout; session + cache cleared on logout | — |
| API inventory | [`docs/api_inventory.md`](docs/api_inventory.md) | — |

## References
1. L. Pham et al., "RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data," WWW Companion, 2025.
2. F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," ICDM, 2008.
3. P. Malhotra et al., "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection," ICML AD Workshop, 2016.
4. A. Deng, B. Hooi, "Graph Neural Network-Based Anomaly Detection in Multivariate Time Series," AAAI, 2021.
5. T. N. Kipf, M. Welling, "Semi-Supervised Classification with Graph Convolutional Networks," ICLR, 2017.

## Licence
MIT — see [LICENSE](LICENSE).
