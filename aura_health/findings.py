"""Finding and SkippedModule containers shared across insight modules."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .stats import Effect


@dataclass
class Finding:
    id: str
    module: str
    title: str
    text: str
    confidence: str                 # high / medium / lead / null / info
    effect: Effect | None = None
    n_text: str = ""
    q: float | None = None
    direction: str = "neutral"      # good / bad / neutral
    actionable: bool = False
    details: list[str] = field(default_factory=list)
    chart: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def rank(self) -> float:
        w = {"high": 3.0, "medium": 2.0, "lead": 1.0, "null": 0.2, "info": 1.5, "none": 0.0}.get(self.confidence, 0.5)
        g = abs(self.effect.g) if (self.effect and self.effect.g is not None) else 0.5
        n = min(self.effect.n_exp, self.effect.n_ctl) if self.effect else 10
        return w * min(g, 1.5) * math.log(max(n, 2)) * (1.3 if self.actionable else 1.0)


@dataclass
class SkippedModule:
    module: str
    label: str
    reason: str
    needed_metrics: list[str] = field(default_factory=list)


def fmt_ci(ci, nd: int = 1, unit: str = "") -> str:
    if ci is None or ci[0] is None:
        return "CI n/a"
    return f"95% CI {ci[0]:+.{nd}f} to {ci[1]:+.{nd}f}{unit}"


def fmt_q(q) -> str:
    if q is None:
        return ""
    return f"q={q:.2f}" if q >= 0.01 else "q<0.01"
