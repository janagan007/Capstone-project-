# Milestone 2 demo video script (target 5:30, hard limit 6:00)

Record yourself (screen + voice). Show your own terminal, code and results. Speak in your own words — the bullets are prompts, not a script to read.
Tools on Windows: OBS Studio (free) or Xbox Game Bar (`Win + Alt + R`). Record at 1080p; enlarge the terminal and editor font size.

**Before recording:** run the full pipeline once so every output exists; create three API keys (viewer, operator, admin) and keep them in a text file off-screen; start `docker compose up` (or uvicorn + streamlit); close notifications and anything personal on screen.

| Time | Show on screen | Say (key points) |
|---|---|---|
| 0:00–0:30 | Title slide or README on GitHub | Name, index, supervisor. Problem: faults spread through microservices, operators need to find the root cause. Research question: does using the service dependency graph help? |
| 0:30–1:15 | GitHub repo: folder structure, commit history, `configs/default.yaml` | Repo layout; every setting that affects results is in one config; seed 42; meaningful commits since the start. |
| 1:15–2:00 | Terminal: `python scripts/preprocess.py` (or its saved log); open `src/archad/data/preprocess.py` | RCAEval data, verified checksums. Steps: clean like RCAEval, 10+10 min window, point labels, z-score fitted on the normal period only (explain the leakage it prevents), service tensor, split by case not by time. |
| 2:00–2:45 | `reports/eda_report.md` + 2 figures | Two or three EDA findings in your own words: fault signatures, which faults are hard, evidence that anomalies propagate to graph neighbours (motivates the GNN). |
| 2:45–3:45 | `artifacts/m2/results.md`, `figures/f1_test.png`, `ac3_test.png`, `scores_<system>.png` | Baselines vs LSTM-AE: one threshold rule for all (best F1 on validation). Read out F1 and AC@3 for one system. Where the LSTM-AE helps and where it does not. One failure mode. Generalisation to RE2. |
| 3:45–4:15 | `docs/architecture/c4-container.png` | Containers: pipeline, training, API, dashboard, stores. Why the API reuses the training preprocessing (no training/serving skew). |
| 4:15–5:15 | Dashboard in the browser | Log in as **operator** → Score a case → pick a held-out case → show the score crossing the threshold after the fault, the first-alarm delay and the ranked root causes (true root cause marked). Log out → log in as **viewer** → "Score a case" page is not available (RBAC). |
| 5:15–5:45 | Terminal: `curl` without a key → 401; `docs/api_inventory.md` | Security by design: hashed keys, roles, rate limiting, validation, session expiry, no outbound calls (SSRF), docs disabled. |
| 5:45–6:00 | README "Project status" table | Next: GNN over the service graph, graph-removed ablation, leave-one-system-out. Thank you. |

Handy commands for the security segment (PowerShell):
```powershell
curl.exe -s http://127.0.0.1:8000/v1/models                        # 401 - no key
curl.exe -s -H "X-API-Key: $env:VIEWER_KEY" http://127.0.0.1:8000/v1/models   # 200
curl.exe -s -H "X-API-Key: $env:VIEWER_KEY" http://127.0.0.1:8000/v1/admin/audit  # 403
```
