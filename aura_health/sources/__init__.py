"""Source adapter interface and registry."""
from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class SourceResult:
    source: str
    daily: pd.DataFrame
    activities: list[dict[str, Any]] = field(default_factory=list)
    nights_detail: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class SourceAdapter(ABC):
    name: str = ""
    display_name: str = ""
    provides: tuple[str, ...] = ()
    limitations: str = ""

    @abstractmethod
    def pull(
        self,
        raw_root: Path,
        since: dt.date | None = None,
        until: dt.date | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Fetch or import raw data into raw_root/<source>/."""

    @abstractmethod
    def normalize(self, raw_root: Path, home_tz_offset: float | None = None) -> SourceResult:
        """Read cached raw data under raw_root/<source>/ and return a canonical SourceResult."""


def get_adapter(name: str) -> SourceAdapter:
    from .apple_health import AppleHealthAdapter
    from .garmin import GarminAdapter
    from .health_connect import HealthConnectAdapter
    from .strava import StravaAdapter
    from .synthetic import SyntheticAdapter

    registry: dict[str, type[SourceAdapter]] = {
        "garmin": GarminAdapter,
        "strava": StravaAdapter,
        "apple_health": AppleHealthAdapter,
        "health_connect": HealthConnectAdapter,
        "demo": SyntheticAdapter,
    }
    key = name.strip().lower()
    if key not in registry:
        raise KeyError(f"Unknown source adapter: {name!r}. Valid: {', '.join(sorted(registry))}")
    return registry[key]()


ALL_ADAPTER_NAMES: tuple[str, ...] = ("garmin", "strava", "apple_health", "health_connect", "demo")
