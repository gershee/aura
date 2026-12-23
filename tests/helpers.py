"""Shared test helpers: cached synthetic datasets/pipelines and @slow marker."""
from __future__ import annotations

import copy
import datetime as dt
import os
import unittest
from functools import lru_cache
from typing import Any

import pandas as pd

from aura_health.findings import Finding, SkippedModule
from aura_health.modules import run_all_modules
from aura_health.normalize import merge_sources
from aura_health.sources import SourceResult
from aura_health.sources.synthetic import (
    DEFAULT_DEMO_DAYS,
    DEFAULT_DEMO_END,
    DEFAULT_DEMO_SEED,
    generate_synthetic_data,
)

# Skipped only when AURA_FAST_TESTS=1; default runs and CI execute the full suite.
slow = unittest.skipIf(
    os.environ.get("AURA_FAST_TESTS") == "1",
    "Skipped slow test (AURA_FAST_TESTS=1)",
)


@lru_cache(maxsize=None)
def _cached_synthetic_source(days: int, end_date: dt.date, seed: int) -> SourceResult:
    return generate_synthetic_data(days=days, end_date=end_date, seed=seed)


@lru_cache(maxsize=None)
def _cached_synthetic_dataset(
    days: int,
    end_date: dt.date,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    res = _cached_synthetic_source(days, end_date, seed)
    return merge_sources([res])


@lru_cache(maxsize=None)
def _cached_synthetic_pipeline(
    days: int,
    end_date: dt.date,
    seed: int,
) -> tuple[list[Finding], dict[str, Any], list[SkippedModule]]:
    df, details, acts = _cached_synthetic_dataset(days, end_date, seed)
    return run_all_modules(df, details=details, activities=acts)


def get_synthetic_source(
    days: int = DEFAULT_DEMO_DAYS,
    end_date: dt.date = DEFAULT_DEMO_END,
    seed: int = DEFAULT_DEMO_SEED,
) -> SourceResult:
    """Return a fresh copy of a cached synthetic SourceResult."""
    res = _cached_synthetic_source(days, end_date, seed)
    return SourceResult(
        source=res.source,
        daily=res.daily.copy(deep=True),
        activities=copy.deepcopy(res.activities),
        nights_detail=copy.deepcopy(res.nights_detail),
        notes=list(res.notes),
    )


def get_synthetic_dataset(
    days: int = DEFAULT_DEMO_DAYS,
    end_date: dt.date = DEFAULT_DEMO_END,
    seed: int = DEFAULT_DEMO_SEED,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Return fresh copies of a cached merged (df, details, activities) tuple."""
    df, details, acts = _cached_synthetic_dataset(days, end_date, seed)
    return df.copy(deep=True), copy.deepcopy(details), copy.deepcopy(acts)


def get_synthetic_pipeline(
    days: int = DEFAULT_DEMO_DAYS,
    end_date: dt.date = DEFAULT_DEMO_END,
    seed: int = DEFAULT_DEMO_SEED,
) -> tuple[
    pd.DataFrame,
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[Finding],
    dict[str, Any],
    list[SkippedModule],
]:
    """Return fresh copies of cached (df, details, activities, findings, ctx, skipped)."""
    df, details, acts = get_synthetic_dataset(days, end_date, seed)
    findings, ctx, skipped = _cached_synthetic_pipeline(days, end_date, seed)
    return df, details, acts, copy.deepcopy(findings), copy.deepcopy(ctx), copy.deepcopy(skipped)
