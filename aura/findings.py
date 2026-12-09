"""Finding container shared by all insight modules."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .stats import Effect


@dataclass
class Finding:
    id: str
    module: str
    title: str                      # short, plain English
    text: str                       # one paragraph: when X, your Y changes Z, n=, confidence
    confidence: str                 # high / medium / lead / null
    effect: Effect | None = None
    n_text: str = ""
    q: float | None = None
    direction: str = "neutral"      # good / bad / neutral (for colouring)
    actionable: bool = False
    details: list[str] = field(default_factory=list)
    chart: dict | None = None       # {"type": "bars"|"line"|"lagbars", ...}
    extra: dict = field(default_factory=dict)

    @property
    def rank(self) -> float:
        w = {"high": 3.0, "medium": 2.0, "lead": 1.0, "null": 0.2, "info": 1.5, "none": 0.0}.get(self.confidence, 0.5)
        g = abs(self.effect.g) if (self.effect and self.effect.g is not None) else 0.5
        n = min(self.effect.n_exp, self.effect.n_ctl) if self.effect else 10
        return w * min(g, 1.5) * math.log(max(n, 2)) * (1.3 if self.actionable else 1.0)


def fmt_ci(ci, nd=1, unit="") -> str:
    if ci is None or ci[0] is None:
        return "CI n/a"
    return f"95% CI {ci[0]:+.{nd}f} to {ci[1]:+.{nd}f}{unit}"


def fmt_q(q) -> str:
    if q is None:
        return ""
    return f"q={q:.2f}" if q >= 0.01 else "q<0.01"
