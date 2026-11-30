"""Authentication (hashed API keys), role-based access control, rate limiting, audit log.

* API keys are random 256-bit tokens created by scripts/create_api_key.py.
  Only their SHA-256 hash is stored (secrets/api_keys.json, git-ignored), so a
  leaked key file does not reveal usable keys. Comparison is constant-time.
* Roles are hierarchical: viewer < operator < admin.
* Rate limiting: sliding 60-second window per key (in-memory; a shared store
  such as Redis would be needed for several API replicas - documented trade-off).
* Audit log: JSON lines with time, key name, role, endpoint, status. Request
  bodies are NOT logged (data minimisation).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

ROLES = {"viewer": 1, "operator": 2, "admin": 3}


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def allows(self, required: str) -> bool:
        return ROLES[self.role] >= ROLES[required]


class KeyStore:
    """Loads {"keys": [{"name", "role", "sha256", "active"}]} and reloads on change."""

    def __init__(self, path: Path):
        self.path = path
        self._mtime = None
        self._keys: list[dict] = []
        self._lock = threading.Lock()

    def _reload(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._keys, self._mtime = [], None
            return
        if mtime != self._mtime:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._keys = [k for k in data.get("keys", []) if k.get("role") in ROLES]
            self._mtime = mtime

    def authenticate(self, presented: str | None) -> Principal | None:
        if not presented or len(presented) > 256:
            return None
        h = hash_key(presented)
        with self._lock:
            self._reload()
            for k in self._keys:
                if k.get("active", True) and hmac.compare_digest(k["sha256"], h):
                    return Principal(k["name"], k["role"])
        return None

    def list_keys(self) -> list[dict]:
        with self._lock:
            self._reload()
            return [{"name": k["name"], "role": k["role"], "active": k.get("active", True),
                     "created": k.get("created")} for k in self._keys]


class RateLimiter:
    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, bucket: str, limit: int, window: float = 60.0) -> float:
        """Return 0 if allowed, else seconds until a slot frees up."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[bucket]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return max(window - (now - q[0]), 1.0)
            q.append(now)
            return 0.0


class AuditLog:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def write(self, **event) -> None:
        event = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

    def tail(self, n: int = 100) -> list[dict]:
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-n:]
        return [json.loads(x) for x in lines]
