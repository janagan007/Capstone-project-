"""Security and behaviour tests for the inference API (runs on SYNTHETIC artefacts)."""
import importlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client(raw_dir, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    spec = importlib.util.spec_from_file_location("preprocess", ROOT / "scripts" / "preprocess.py")
    pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pre)
    pre.main(["--raw", str(raw_dir), "--out", str(tmp / "processed")])
    from archad.evaluation import run

    run.main(["--processed", str(tmp / "processed"), "--out", str(tmp / "m2"), "--quick"])

    from archad.service.security import hash_key

    keys = {"viewer": "k-view", "operator": "k-op", "admin": "k-admin"}
    (tmp / "keys.json").write_text(json.dumps({"keys": [
        {"name": r, "role": r, "sha256": hash_key(k)} for r, k in keys.items()]}))

    mp = pytest.MonkeyPatch()
    mp.setenv("ARCHAD_ARTIFACTS", str(tmp / "m2"))
    mp.setenv("ARCHAD_KEYS_FILE", str(tmp / "keys.json"))
    mp.setenv("ARCHAD_AUDIT_FILE", str(tmp / "audit.jsonl"))
    mp.setenv("ARCHAD_SCORE_RATE_LIMIT_PER_MINUTE", "5")
    import archad.service.app as appmod

    appmod = importlib.reload(appmod)
    from fastapi.testclient import TestClient

    c = TestClient(appmod.app)
    c.keys = keys
    c.processed = tmp / "processed"
    yield c
    mp.undo()


def payload(client, model="lstm-ae"):
    cases = pd.read_csv(client.processed / "cases.csv")
    row = cases[cases.split == "test"].iloc[0]
    df = pd.read_csv(row.metrics_path).drop(columns=[], errors="ignore")
    df = df[(df.time >= row.inject_time - 600) & (df.time < row.inject_time + 600)].ffill().fillna(0)
    df = df.replace([float("inf")], 0)
    return {"system": row.system, "model": model, "time": df.time.astype(int).tolist(),
            "metrics": {c: df[c].astype(float).tolist() for c in df.columns if c != "time"}}, row


def test_health_is_public(client):
    assert client.get("/health").json()["status"] == "ok"


def test_docs_disabled_by_default(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_requires_api_key(client):
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"X-API-Key": "wrong"}).status_code == 401


def test_rbac(client):
    v = {"X-API-Key": client.keys["viewer"]}
    o = {"X-API-Key": client.keys["operator"]}
    assert client.get("/v1/models", headers=v).status_code == 200
    assert client.get("/v1/admin/audit", headers=v).status_code == 403
    assert client.get("/v1/admin/audit", headers=o).status_code == 403
    body, _ = payload(client)
    assert client.post("/v1/score", json=body, headers=v).status_code == 403


def test_security_headers(client):
    r = client.get("/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["Cache-Control"] == "no-store"


def test_score_detects_and_ranks(client):
    body, row = payload(client)
    r = client.post("/v1/score", json=body, headers={"X-API-Key": client.keys["operator"]})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["alarm"] is True
    assert res["first_alarm_time"] >= body["time"][0] + 600
    assert row.root_cause in [x["service"] for x in res["root_causes"]][:3]


def test_validation_rejects_bad_input(client):
    h = {"X-API-Key": client.keys["operator"]}
    body, _ = payload(client)
    bad = dict(body, system="evil-system")
    assert client.post("/v1/score", json=bad, headers=h).status_code == 422
    bad = dict(body, metrics={"bad name!": body["time"]})
    assert client.post("/v1/score", json=bad, headers=h).status_code == 422
    bad = dict(body, time=body["time"][::-1])
    assert client.post("/v1/score", json=bad, headers=h).status_code == 422
    bad = dict(body, extra_field=1)
    assert client.post("/v1/score", json=bad, headers=h).status_code == 422


def test_body_size_limit(client):
    h = {"X-API-Key": client.keys["operator"], "Content-Length": str(10**9), "Content-Type": "application/json"}
    assert client.post("/v1/score", content=b"{}", headers=h).status_code == 413


def test_rate_limit_and_audit(client):
    h = {"X-API-Key": client.keys["operator"]}
    codes = [client.post("/v1/score", json={}, headers=h).status_code for _ in range(8)]
    assert 429 in codes
    events = client.get("/v1/admin/audit", headers={"X-API-Key": client.keys["admin"]}).json()["events"]
    assert any(e["status"] == 429 for e in events)
    assert all("metrics" not in json.dumps(e) for e in events)       # no request bodies logged
