"""Aura deep insights engine: dataset builder, gated card computation, and SVG renderers."""
from __future__ import annotations

from .compute import compute_cards, ensure_cache, export_cards
from .render import (
    load_deep_cards,
    refresh_deep_cards,
    render_deep_card,
    render_deep_insights_section,
    render_extra_deep_cards_drawer,
)

__all__ = [
    "compute_cards",
    "ensure_cache",
    "export_cards",
    "load_deep_cards",
    "refresh_deep_cards",
    "render_deep_card",
    "render_deep_insights_section",
    "render_extra_deep_cards_drawer",
]
