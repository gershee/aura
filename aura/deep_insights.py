"""Compatibility facade for Aura deep insight cards."""
from __future__ import annotations

from .insights import (
    compute_cards,
    ensure_cache,
    export_cards,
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
