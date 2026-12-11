"""Aura gated deep insights engine: dataset builder, 13 gated cards, and SVG renderers."""
from __future__ import annotations

from .compute import compute_cards_from_frames
from .dataset import build_analysis_tables
from .render import render_deep_card, render_deep_insights_section, render_extra_deep_cards_drawer

__all__ = [
    "build_analysis_tables",
    "compute_cards_from_frames",
    "render_deep_card",
    "render_deep_insights_section",
    "render_extra_deep_cards_drawer",
]
