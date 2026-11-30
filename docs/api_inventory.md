# API inventory — archad inference service

Base URL (local / Docker): `http://127.0.0.1:8000` (bound to localhost only).
Authentication: header `X-API-Key`. Keys are created with `scripts/create_api_key.py`; only SHA-256 hashes are stored.
Interactive docs (`/docs`, `/openapi.json`) are **disabled** unless `ARCHAD_ENABLE_DOCS=true`.

| Method | Path | Role | Rate limit (per key/min) | Purpose | Input validation | Data returned |
|---|---|---|---|---|---|---|
| GET | `/health` | public | — | Liveness check (Docker healthcheck) | none | status, version |
| GET | `/v1/me` | viewer | 120 | Validate a key (dashboard login) | header only | key name, role |
| GET | `/v1/models` | viewer | 120 | Trained systems, thresholds, model size | header only | per-system metadata |
| GET | `/v1/results` | viewer | 120 | Evaluation tables (detection, RCA) | header only | aggregate metrics only |
| POST | `/v1/score` | operator | 20 | Score a telemetry window; detect anomaly; rank root-cause services | `ScoreRequest`: system/model allow-list, 120–7200 time points strictly increasing, ≤1000 metrics, names `^[A-Za-z0-9._-]{1,128}$`, finite values, aligned lengths, no extra fields, body ≤ 8 MB | scores, threshold, first alarm, top-k services |
| GET | `/v1/admin/keys` | admin | 120 | List keys (name, role, active) — never hashes | header only | key metadata |
| GET | `/v1/admin/audit?n=` | admin | 120 | Latest audit events (n clamped 1–1000) | `n` integer | time, key name, role, endpoint, status |

## Cross-cutting controls
| Control | Implementation |
|---|---|
| Access control | Role hierarchy viewer < operator < admin (`security.py`) |
| Rate limiting | Sliding 60 s window per key; HTTP 429 + `Retry-After` |
| Body size | 413 if `Content-Length` > limit; 411 if missing on POST |
| Error handling | Validation errors return field + message only, never submitted values; no stack traces |
| Logging | Audit log without request bodies (data minimisation) |
| Headers | `nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`, CSP `default-src 'none'`, `Referrer-Policy: no-referrer` |
| SSRF | The service makes no outbound network calls; the dashboard's API URL is fixed by server configuration |
| Secrets | Environment variables / Docker secret; `.env`, `secrets/` git-ignored |
| Deployment | Containers run as non-root, read-only filesystem, `no-new-privileges`, ports bound to 127.0.0.1 |
| Artefact loading | Model files are loaded only from the service's own artefact folder; PyTorch with `weights_only=True` |

## Known limitations (documented trade-offs)
- In-memory rate limiter and key cache: correct for one API process; several replicas would need a shared store (e.g. Redis).
- No TLS inside Docker Compose: acceptable on localhost; a reverse proxy with TLS is required for any network deployment.
