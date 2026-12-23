"""archad inference API (FastAPI).

Run locally:   uvicorn archad.service.app:app --host 127.0.0.1 --port 8000
API inventory: docs/api_inventory.md

Security controls (Milestone 1, "Security by design"):
  access control   X-API-Key -> hashed key store -> role (viewer < operator < admin)
  rate limiting    per key, sliding 60 s window; stricter limit on /v1/score
  input validation Pydantic schemas with size/shape/finite checks; body size cap
  sensitive data   no request bodies in logs; generic error messages; no secrets in code
  configuration    docs UI disabled unless ARCHAD_ENABLE_DOCS=true; security headers
  SSRF             the service makes no outbound network calls
"""
from __future__ import annotations

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from .. import __version__
from .inference import ModelRegistry, score_request
from .schemas import ScoreRequest, ScoreResponse
from .security import AuditLog, KeyStore, Principal, RateLimiter
from .settings import get_settings

settings = get_settings()
keys = KeyStore(settings.keys_file)
limiter = RateLimiter()
audit = AuditLog(settings.audit_file)
registry = ModelRegistry(settings.artifacts_dir, settings.final_dir)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

app = FastAPI(
    title="archad API", version=__version__,
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url=None, openapi_url="/openapi.json" if settings.enable_docs else None,
)


@app.middleware("http")
async def guard(request: Request, call_next):
    # body size cap (checked before parsing)
    length = request.headers.get("content-length")
    if request.method in ("POST", "PUT", "PATCH") and length is None:
        return JSONResponse({"detail": "content-length required"}, status_code=411)
    if length and (not length.isdigit() or int(length) > settings.max_body_bytes):
        return JSONResponse({"detail": "request body too large"}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    # return field + message only, never echo the submitted values back
    errors = [{"loc": list(e.get("loc", []))[:4], "msg": str(e.get("msg", ""))[:200]} for e in exc.errors()[:10]]
    return JSONResponse({"detail": errors}, status_code=422)


def require(role: str, bucket: str = "default"):
    def dep(request: Request, key: str | None = Depends(api_key_header)) -> Principal:
        principal = keys.authenticate(key)
        endpoint = request.url.path
        if principal is None:
            audit.write(who=None, role=None, endpoint=endpoint, status=401)
            raise HTTPException(401, "invalid or missing API key")
        limit = settings.score_rate_limit_per_minute if bucket == "score" else settings.rate_limit_per_minute
        wait = limiter.check(f"{principal.name}:{bucket}", limit)
        if wait:
            audit.write(who=principal.name, role=principal.role, endpoint=endpoint, status=429)
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(int(wait))})
        if not principal.allows(role):
            audit.write(who=principal.name, role=principal.role, endpoint=endpoint, status=403)
            raise HTTPException(403, f"requires role '{role}'")
        audit.write(who=principal.name, role=principal.role, endpoint=endpoint, status=200)
        return principal
    return dep


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/v1/me")
def me(p: Principal = Depends(require("viewer"))):
    return {"name": p.name, "role": p.role}


@app.get("/v1/models")
def models(_: Principal = Depends(require("viewer"))):
    out = []
    for system in registry.systems():
        meta = registry.get(system)["meta"]
        out.append({"system": system, "services": len(meta["vocab"]), "thresholds": meta["thresholds"],
                    "models": sorted(registry.get(system)["models"]),
                    "lstm_ae_parameters": meta["lstm_ae_parameters"]})
    return {"models": out}


@app.get("/v1/results")
def results(_: Principal = Depends(require("viewer"))):
    out = {}
    for name in ("detection", "rca"):
        f = settings.artifacts_dir / f"{name}.csv"
        out[name] = pd.read_csv(f).round(4).to_dict(orient="records") if f.exists() else []
    for name in ("rca", "loso_rca"):                       # final experiments (GNN + ablations)
        f = settings.final_dir / f"{name}.csv"
        if f.exists():
            df = pd.read_csv(f)
            if "seed" in df:
                df = df[df["seed"] == 42]
            cols = [c for c in ("system", "split", "model", "AC@1", "AC@3", "Avg@5", "cases") if c in df]
            out[f"final_{name}"] = df[cols].round(3).to_dict(orient="records")
    return out


@app.post("/v1/score", response_model=ScoreResponse)
def score(req: ScoreRequest, _: Principal = Depends(require("operator", bucket="score"))):
    try:
        return score_request(req, registry, settings.reference_seconds)
    except KeyError:
        raise HTTPException(404, "no trained model for this system and model") from None
    except ValueError as e:
        raise HTTPException(422, str(e)[:200]) from None


@app.get("/v1/admin/keys")
def list_keys(_: Principal = Depends(require("admin"))):
    return {"keys": keys.list_keys()}


@app.get("/v1/admin/audit")
def audit_tail(n: int = 100, _: Principal = Depends(require("admin"))):
    return {"events": audit.tail(max(1, min(n, 1000)))}
