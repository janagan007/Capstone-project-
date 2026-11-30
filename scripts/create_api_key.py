"""Create (or deactivate) an API key for the archad service.

    python scripts/create_api_key.py --name janagan-admin --role admin
    python scripts/create_api_key.py --name demo-operator --role operator
    python scripts/create_api_key.py --name demo-viewer --role viewer
    python scripts/create_api_key.py --deactivate demo-viewer

The key is printed ONCE. Only its SHA-256 hash is written to the key file
(default secrets/api_keys.json, git-ignored). Store the key in a password manager.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from archad.service.security import ROLES, hash_key  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--role", choices=sorted(ROLES))
    ap.add_argument("--deactivate", metavar="NAME")
    ap.add_argument("--file", default="secrets/api_keys.json")
    a = ap.parse_args(argv)

    path = Path(a.file)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {"keys": []}

    if a.deactivate:
        hits = [k for k in data["keys"] if k["name"] == a.deactivate]
        for k in hits:
            k["active"] = False
        path.write_text(json.dumps(data, indent=2))
        print(f"Deactivated {len(hits)} key(s) named {a.deactivate}")
        return 0

    if not a.name or not a.role:
        ap.error("--name and --role are required")
    if any(k["name"] == a.name and k.get("active", True) for k in data["keys"]):
        ap.error(f"an active key named {a.name} already exists")
    key = "ak_" + secrets.token_urlsafe(32)
    data["keys"].append({"name": a.name, "role": a.role, "sha256": hash_key(key), "active": True,
                         "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    path.write_text(json.dumps(data, indent=2))
    print(f"API key for {a.name} ({a.role}) - shown once, store it safely:\n\n    {key}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
