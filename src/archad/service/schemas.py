"""Request / response schemas. Every input is bounded and validated (Pydantic v2)."""
from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SystemName = Literal["online-boutique", "sock-shop", "train-ticket"]
ModelName = Literal["gnn", "3-sigma", "isolation-forest", "lstm-ae"]
_METRIC_RE = re.compile(r"^[A-Za-z0-9._\-]{1,128}$")

MIN_POINTS, MAX_POINTS, MAX_METRICS = 120, 7200, 1000


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: SystemName
    model: ModelName = "lstm-ae"
    time: list[int] = Field(min_length=MIN_POINTS, max_length=MAX_POINTS,
                            description="Unix seconds, strictly increasing")
    metrics: dict[str, list[float]] = Field(
        description="metric name '<service>_<metric>' -> values aligned with `time`")
    inject_time: int | None = Field(
        default=None, description="Optional known fault time; otherwise the first alarm is used for RCA")
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("time")
    @classmethod
    def _increasing(cls, v):
        if any(b <= a for a, b in zip(v, v[1:])):
            raise ValueError("time must be strictly increasing")
        if v[0] < 0 or v[-1] > 4_102_444_800:          # year 2100
            raise ValueError("time out of range")
        return v

    @field_validator("metrics")
    @classmethod
    def _metrics(cls, v):
        if not 1 <= len(v) <= MAX_METRICS:
            raise ValueError(f"between 1 and {MAX_METRICS} metrics required")
        for name, values in v.items():
            if not _METRIC_RE.match(name):
                raise ValueError(f"invalid metric name: {name[:40]!r}")
            if any(not math.isfinite(x) for x in values):
                raise ValueError(f"non-finite value in {name}")
        return v

    @model_validator(mode="after")
    def _aligned(self):
        n = len(self.time)
        bad = [k for k, vals in self.metrics.items() if len(vals) != n]
        if bad:
            raise ValueError(f"{len(bad)} metric(s) not aligned with time, e.g. {bad[0][:40]}")
        if self.inject_time is not None and not (self.time[0] < self.inject_time <= self.time[-1]):
            raise ValueError("inject_time must lie inside the time range")
        return self


class RootCause(BaseModel):
    service: str
    score: float


class ScoreResponse(BaseModel):
    system: str
    model: str
    threshold: float
    time: list[int]
    scores: list[float | None]
    alarm: bool
    first_alarm_time: int | None
    rca_from_time: int | None
    root_causes: list[RootCause]
    services_scored: int
    unknown_services: list[str]
