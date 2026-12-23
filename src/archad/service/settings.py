"""Service settings - read from environment variables only (never hard-coded secrets)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path
    final_dir: Path
    keys_file: Path
    audit_file: Path
    enable_docs: bool
    max_body_bytes: int
    rate_limit_per_minute: int
    score_rate_limit_per_minute: int
    reference_seconds: int


def get_settings() -> Settings:
    return Settings(
        artifacts_dir=Path(os.environ.get("ARCHAD_ARTIFACTS", "artifacts/m2")),
        final_dir=Path(os.environ.get("ARCHAD_FINAL_ARTIFACTS", "artifacts/final")),
        keys_file=Path(os.environ.get("ARCHAD_KEYS_FILE", "secrets/api_keys.json")),
        audit_file=Path(os.environ.get("ARCHAD_AUDIT_FILE", "logs/audit.jsonl")),
        enable_docs=os.environ.get("ARCHAD_ENABLE_DOCS", "false").lower() == "true",
        max_body_bytes=_int("ARCHAD_MAX_BODY_BYTES", 8 * 1024 * 1024),
        rate_limit_per_minute=_int("ARCHAD_RATE_LIMIT_PER_MINUTE", 120),
        score_rate_limit_per_minute=_int("ARCHAD_SCORE_RATE_LIMIT_PER_MINUTE", 20),
        reference_seconds=_int("ARCHAD_REFERENCE_SECONDS", 600),
    )
