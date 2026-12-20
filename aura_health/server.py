"""Localhost-only HTTP server serving the Aura Hub, full report, Universe, and Ask/Crunch API."""
from __future__ import annotations

import datetime as dt
import html
import json
import math
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pandas as pd

from . import __version__
from .ask import ask_aura
from .config import AuraConfig
from .credentials import CredentialStore, redact_secrets
from .factpack import CRUNCH_METRIC_GROUPS, CRUNCH_METRIC_LABELS
from .findings import Finding, SkippedModule
from .llm import LLMError
from .report import _humanize_visible, findings_to_json, render_report_html
from .universe import build_universe_payload, render_universe_standalone_html

MAX_HISTORY_ITEMS = 20

BAND_COPY: dict[str, dict[str, str]] = {
    "recovered": {
        "label": "Recovered",
        "headline": "Well recovered today",
        "summary": "Sleep and recovery signals look strong — good window to build or keep your rhythm.",
        "tone": "tone-good",
        "pill_tone": "pill-good",
        "ring_cls": "band-recovered",
    },
    "fine": {
        "label": "Steady",
        "headline": "Steady and ready today",
        "summary": "Recovery is in a normal range — stick with your usual training rhythm and sleep schedule.",
        "tone": "tone-teal",
        "pill_tone": "pill-good",
        "ring_cls": "band-fine",
    },
    "strained": {
        "label": "Strained",
        "headline": "A little strained today",
        "summary": "Accumulated sleep debt is elevated — favor easy effort today and aim for an early night.",
        "tone": "tone-amber",
        "pill_tone": "pill-amber",
        "ring_cls": "band-strained",
    },
    "depleted": {
        "label": "Depleted",
        "headline": "Take it easy today",
        "summary": "Recovery load is high — prioritize rest, hydration, and extra sleep tonight.",
        "tone": "tone-bad",
        "pill_tone": "pill-bad",
        "ring_cls": "band-depleted",
    },
}

HUB_CSS = """
:root {
  color-scheme: dark;
  --bg: #111315;
  --surface: #191C20;
  --surface-2: #22262C;
  --surface-quiet: #15181C;
  --ink: #F2EFE9;
  --ink-2: #CBC7BE;
  --muted: #9D9A92;
  --line: rgba(242, 239, 233, 0.09);
  --line-strong: rgba(242, 239, 233, 0.18);
  --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 10px 28px rgba(0, 0, 0, 0.30);
  --shadow-hover: 0 3px 10px rgba(0, 0, 0, 0.45), 0 16px 36px rgba(0, 0, 0, 0.38);
  --good: #5CC495;
  --good-soft: rgba(92, 196, 149, 0.15);
  --teal: #5CC495;
  --teal-soft: rgba(92, 196, 149, 0.14);
  --amber: #E8A652;
  --amber-soft: rgba(232, 166, 82, 0.16);
  --bad: #EA7878;
  --bad-soft: rgba(234, 120, 120, 0.16);
  --accent: #82B0DA;
  --accent-soft: rgba(130, 176, 218, 0.15);
  --ring-track: rgba(242, 239, 233, 0.12);
  --topbar-bg: rgba(17, 19, 21, 0.88);
  --serif: ui-serif, "New York", Georgia, serif;
  --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace;
}
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; overflow-x: clip; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 15px;
  line-height: 1.5;
  overflow-x: clip;
  -webkit-font-smoothing: antialiased;
}
.hidden { display: none !important; }
a:focus-visible, button:focus-visible, input:focus-visible, summary:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

/* Sticky topbar */
.hub-topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--topbar-bg);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border-bottom: 1px solid var(--line);
}
.hub-topbar-inner {
  max-width: 1120px;
  margin: 0 auto;
  padding: 10px 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.hub-brand-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  min-width: 0;
}
.hub-brand-left { display: inline-flex; align-items: center; gap: 10px; min-width: 0; }
.hub-wordmark {
  font-family: var(--serif);
  font-size: 21px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
  display: inline-flex;
  align-items: center;
  gap: 8px;
  text-decoration: none;
}
.hub-wordmark-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--good);
  box-shadow: 0 0 8px rgba(92, 196, 149, 0.55);
  flex: 0 0 9px;
}
.hub-top-status {
  font-size: 12px;
  font-weight: 600;
  color: var(--good);
  background: var(--good-soft);
  padding: 2px 9px;
  border-radius: 999px;
  white-space: nowrap;
}
.hub-top-status.st-offline { color: var(--muted); background: var(--surface-2); }
.hub-top-link {
  display: inline-flex;
  align-items: center;
  min-height: 34px;
  padding: 0 11px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  color: var(--accent);
  background: var(--accent-soft);
  border: 1px solid rgba(130, 176, 218, 0.28);
  text-decoration: none;
  white-space: nowrap;
}
.hub-top-link:hover { background: rgba(130, 176, 218, 0.24); }
.hub-sec-nav { display: flex; gap: 7px; }
.hub-sec-pill {
  flex: 1 1 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 32px;
  padding: 0 10px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  color: var(--ink-2);
  background: var(--surface);
  border: 1px solid var(--line);
  text-decoration: none;
  white-space: nowrap;
  transition: border-color 0.15s ease, color 0.15s ease;
}
.hub-sec-pill:hover { border-color: var(--accent); color: var(--accent); }
@media (min-width: 760px) {
  .hub-topbar-inner {
    flex-direction: row;
    align-items: center;
    justify-content: space-between;
    padding: 10px 24px;
  }
  .hub-sec-nav { flex: 0 0 auto; }
  .hub-sec-pill { flex: 0 0 auto; padding: 0 14px; }
}

/* Main layout */
.hub-main {
  max-width: 1120px;
  margin: 0 auto;
  padding: 16px 16px 28px;
  display: flex;
  flex-direction: column;
  gap: 24px;
}
@media (min-width: 760px) {
  .hub-main { padding: 20px 24px 36px; gap: 26px; }
}
.hub-sec { scroll-margin-top: 90px; min-width: 0; }
.hub-sec-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}
.hub-sec-heading {
  margin: 0;
  font-family: var(--serif);
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.2;
  color: var(--ink);
}
.hub-sec-note { font-size: 12.5px; color: var(--muted); }
.hub-sec-dek { margin: 4px 0 0; font-size: 14px; color: var(--muted); }
.hub-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 18px 20px;
  box-shadow: var(--shadow);
  min-width: 0;
}

/* Verdict hero */
.hub-hero-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
  border-left: 4px solid var(--teal);
}
.hub-hero-card.tone-good { border-left-color: var(--good); }
.hub-hero-card.tone-teal { border-left-color: var(--teal); }
.hub-hero-card.tone-amber { border-left-color: var(--amber); }
.hub-hero-card.tone-bad { border-left-color: var(--bad); }
.hub-hero-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px 12px;
}
.hub-eyebrow {
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}
.hub-updated { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.hub-hero-headline {
  margin: 0;
  font-family: var(--serif);
  font-size: clamp(26px, 5vw, 34px);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.12;
  color: var(--ink);
}
.hub-hero-headline.tone-good { color: var(--good); }
.hub-hero-headline.tone-teal { color: var(--teal); }
.hub-hero-headline.tone-amber { color: var(--amber); }
.hub-hero-headline.tone-bad { color: var(--bad); }
.hub-hero-summary {
  margin: 0;
  font-size: 15.5px;
  line-height: 1.48;
  color: var(--ink-2);
  max-width: 72ch;
}
.hub-hero-pills {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 2px;
}
.debt-pill-wrap { display: inline-flex; align-items: center; gap: 5px; }
.metric-pill {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  padding: 3px 11px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  background: var(--surface-2);
  color: var(--ink-2);
}
.metric-pill.pill-good { background: var(--good-soft); color: var(--good); }
.metric-pill.pill-amber { background: var(--amber-soft); color: var(--amber); }
.metric-pill.pill-bad { background: var(--bad-soft); color: var(--bad); }
.info-btn {
  width: 26px;
  height: 26px;
  padding: 0;
  border-radius: 50%;
  border: 1px solid var(--line-strong);
  background: var(--surface-2);
  color: var(--muted);
  font-family: var(--sans);
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.info-btn:hover, .info-btn[aria-expanded="true"] {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}
.tooltip-box {
  padding: 10px 13px;
  border-radius: 12px;
  background: var(--surface-2);
  border: 1px solid var(--line);
  font-size: 13.5px;
  line-height: 1.48;
  color: var(--ink-2);
}

/* Explore 4-tile grid */
.explore-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
.hub-tile {
  position: relative;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 12px;
  padding: 16px;
  border-radius: 18px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink);
  text-decoration: none;
  box-shadow: var(--shadow);
  min-width: 0;
  overflow: hidden;
  transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.hub-tile:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-hover);
  border-color: var(--accent);
}
.tile-report, .tile-ask {
  grid-column: span 2;
  flex-direction: row;
  align-items: center;
  gap: 16px;
}
.tile-report {
  background: linear-gradient(135deg, var(--surface) 0%, var(--teal-soft) 165%);
}
.tile-ask {
  background: linear-gradient(135deg, var(--surface) 0%, var(--accent-soft) 165%);
}
.tile-universe, .tile-maps {
  background:
    radial-gradient(120% 85% at 88% 12%, rgba(252, 76, 2, 0.22), transparent 58%),
    radial-gradient(110% 85% at 12% 88%, rgba(56, 189, 248, 0.16), transparent 60%),
    #0A0D15;
  border-color: rgba(255, 255, 255, 0.11);
  color: #F3F5FA;
}
.tile-universe:hover, .tile-maps:hover { border-color: rgba(252, 76, 2, 0.62); }
.tile-body { display: flex; flex-direction: column; gap: 4px; min-width: 0; flex: 1 1 auto; }
.tile-kicker {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}
.tile-universe .tile-kicker, .tile-maps .tile-kicker { color: #8EA1BD; }
.tile-title {
  font-family: var(--serif);
  font-size: 19px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.2;
  color: var(--ink);
}
.tile-universe .tile-title, .tile-maps .tile-title { color: #F3F5FA; }
.tile-stat { font-size: 14.5px; font-weight: 700; font-variant-numeric: tabular-nums; color: #F3F5FA; }
.tile-sub { font-size: 13px; line-height: 1.4; color: var(--muted); }
.tile-universe .tile-sub, .tile-maps .tile-sub { color: #A9B6CC; }
.tile-cta { margin-top: 4px; font-size: 13px; font-weight: 700; color: var(--accent); }
.tile-universe .tile-cta { color: #FF7A45; }
.tile-maps .tile-cta { color: #5CCBFF; }

.tile-visual {
  flex: 0 0 auto;
  display: flex;
  align-items: center;
  justify-content: center;
}
.visual-report {
  width: 88px;
  height: 88px;
}
.visual-ask {
  width: 86px;
  height: 70px;
  border-radius: 14px;
  background: var(--surface-2);
  border: 1px solid var(--line);
}
.visual-globe, .visual-map {
  width: 100%;
  height: 88px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255, 255, 255, 0.07);
}
.ring-svg { width: 88px; height: 88px; display: block; }
.ring-track { fill: none; stroke: var(--ring-track); stroke-width: 8; }
.ring-arc {
  fill: none;
  stroke-width: 8;
  stroke-linecap: round;
  transform: rotate(-90deg);
  transform-origin: 48px 48px;
  stroke: var(--teal);
}
.ring-arc.band-recovered { stroke: var(--good); }
.ring-arc.band-fine { stroke: var(--teal); }
.ring-arc.band-strained { stroke: var(--amber); }
.ring-arc.band-depleted { stroke: var(--bad); }
.ring-arc.band-neutral { stroke: var(--muted); }
.ring-num {
  fill: var(--ink);
  font-family: var(--sans);
  font-size: 22px;
  font-weight: 750;
  font-variant-numeric: tabular-nums;
  text-anchor: middle;
}
.ring-sub {
  fill: var(--muted);
  font-family: var(--sans);
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-anchor: middle;
}
.art-svg { width: 100%; height: 100%; display: block; }
.globe-meridian { fill: none; stroke: rgba(163, 174, 194, 0.24); stroke-width: 1.1; }
.globe-rim { fill: rgba(56, 189, 248, 0.06); stroke: rgba(163, 174, 194, 0.38); stroke-width: 1.3; }
.globe-arc { fill: none; stroke: #FC4C02; stroke-width: 2.2; stroke-linecap: round; }
.globe-arc-cyan { fill: none; stroke: #38BDF8; stroke-width: 1.5; stroke-linecap: round; opacity: 0.85; }
.globe-dot { fill: #FF8A3D; }
.globe-dot-cyan { fill: #5CCBFF; }
.map-grid { fill: none; stroke: rgba(255, 255, 255, 0.08); stroke-width: 1; }
.map-route-glow { fill: none; stroke: rgba(252, 76, 2, 0.28); stroke-width: 6.5; stroke-linecap: round; stroke-linejoin: round; }
.map-route { fill: none; stroke: #FC4C02; stroke-width: 2.6; stroke-linecap: round; stroke-linejoin: round; }
.map-route-alt { fill: none; stroke: #38BDF8; stroke-width: 1.6; stroke-linecap: round; stroke-dasharray: 4 3; opacity: 0.85; }
.ask-wave { fill: none; stroke: var(--accent); stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
.ask-wave-area { fill: var(--accent-soft); }
.ask-dot { fill: var(--teal); }

@media (min-width: 960px) {
  .explore-grid {
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
  }
  .tile-report, .tile-ask {
    grid-column: span 1;
    flex-direction: column;
    align-items: stretch;
  }
  .visual-report {
    width: 100%;
    height: 112px;
    border-radius: 12px;
    background: rgba(17, 19, 21, 0.35);
    border: 1px solid var(--line);
  }
  .ring-svg { width: 92px; height: 92px; }
  .visual-globe, .visual-map, .visual-ask {
    width: 100%;
    height: 112px;
  }
  .hub-tile { padding: 18px; }
}

/* Ask Aura & Crunch */
.ask-card { display: flex; flex-direction: column; gap: 11px; }
.ask-head { display: flex; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; gap: 8px 12px; }
.offline-banner {
  padding: 10px 13px;
  border-radius: 12px;
  border: 1px solid rgba(130, 176, 218, 0.28);
  background: var(--accent-soft);
  color: var(--ink-2);
  font-size: 13.5px;
  line-height: 1.45;
}
.offline-banner strong { color: var(--accent); }
.offline-banner code {
  font-family: var(--mono);
  font-size: 12.5px;
  background: rgba(17, 19, 21, 0.45);
  padding: 1px 6px;
  border-radius: 6px;
  color: var(--ink);
}
.ask-form { display: flex; align-items: stretch; gap: 8px; }
.ask-input {
  flex: 1 1 auto;
  min-width: 0;
  min-height: 44px;
  padding: 0 13px;
  border-radius: 12px;
  border: 1px solid var(--line-strong);
  background: var(--surface-2);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 15px;
}
.ask-input::placeholder { color: var(--muted); }
.btn-primary {
  min-height: 44px;
  padding: 0 18px;
  border-radius: 12px;
  border: 1px solid var(--teal);
  background: var(--teal);
  color: #0E1512;
  font-family: var(--sans);
  font-size: 14.5px;
  font-weight: 700;
  cursor: pointer;
  white-space: nowrap;
  transition: opacity 0.15s ease;
}
.btn-primary:hover:not(:disabled) { opacity: 0.92; }
.btn-primary:disabled { opacity: 0.5; cursor: default; }
.chips-row { display: flex; flex-wrap: wrap; gap: 7px; }
.hub-chip {
  display: inline-flex;
  align-items: center;
  min-height: 32px;
  padding: 4px 11px;
  border-radius: 999px;
  border: 1px solid var(--line-strong);
  background: var(--surface-2);
  color: var(--ink-2);
  font-family: var(--sans);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
  transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}
.hub-chip:hover:not(:disabled) {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}
.hub-chip.chip-recent {
  border-color: rgba(92, 196, 149, 0.36);
  background: var(--teal-soft);
  color: var(--teal);
}
.hub-chip:disabled { opacity: 0.5; cursor: default; }

/* Crunch panel */
.crunch-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 13px 14px;
  border-radius: 15px;
  border: 1px solid var(--line);
  background: var(--surface-quiet);
}
.crunch-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 4px 10px;
}
.crunch-title { font-family: var(--serif); font-size: 17px; font-weight: 700; color: var(--ink); }
.crunch-sub { font-size: 13px; color: var(--muted); }
.crunch-section { display: flex; flex-direction: column; gap: 6px; }
.crunch-label {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
}
.crunch-chips { display: flex; flex-wrap: wrap; gap: 7px; }
.crunch-chip {
  min-height: 36px;
  padding: 5px 12px;
  font-size: 13px;
  font-weight: 600;
  border-radius: 999px;
}
.crunch-chip-active, .crunch-chip-active:hover:not(:disabled) {
  border-color: var(--teal);
  background: var(--teal-soft);
  color: var(--teal);
}
.crunch-date-row { display: flex; flex-wrap: wrap; gap: 10px; }
.date-field {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
}
.date-input {
  min-height: 38px;
  padding: 0 10px;
  border-radius: 10px;
  border: 1px solid var(--line-strong);
  background: var(--surface);
  color: var(--ink);
  color-scheme: dark;
  font-family: var(--sans);
  font-size: 14px;
}
.crunch-question { width: 100%; }
.crunch-submit { width: 100%; }
.crunch-hint { font-size: 12.5px; color: var(--bad); font-weight: 600; }

.hub-err {
  padding: 9px 12px;
  border-radius: 12px;
  border: 1px solid var(--bad);
  background: var(--bad-soft);
  color: var(--bad);
  font-size: 13.5px;
  font-weight: 600;
}
.answer-card {
  padding: 14px 16px;
  border-radius: 14px;
  border: 1px solid var(--line);
  border-left: 3.5px solid var(--teal);
  background: var(--surface-quiet);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.answer-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 6px 12px;
}
.answer-q { font-family: var(--serif); font-size: 16.5px; font-weight: 700; color: var(--ink); }
.answer-meta { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.answer-body { font-size: 14.5px; line-height: 1.55; color: var(--ink-2); }
.answer-body p { margin: 4px 0; }
.answer-body ul { margin: 6px 0; padding-left: 18px; }
.answer-body li { margin: 3px 0; }
.answer-body strong { color: var(--ink); }

.history-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--line);
}
.history-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.history-item {
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface-quiet);
  overflow: hidden;
}
.history-item summary {
  cursor: pointer;
  list-style: none;
  padding: 9px 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--ink);
}
.history-item summary::-webkit-details-marker { display: none; }
.history-mode {
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--surface-2);
  color: var(--muted);
  white-space: nowrap;
}
.history-body { padding: 10px 12px; border-top: 1px solid var(--line); }

/* Data & refresh row */
.quiet-heading {
  margin: 0;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
}
.quiet-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 12px;
}
@media (min-width: 720px) {
  .quiet-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
}
.quiet-card {
  background: var(--surface-quiet);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.quiet-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
.quiet-title { margin: 0; font-size: 15px; font-weight: 700; color: var(--ink); }
.quiet-meta { font-size: 13px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
.quiet-status {
  font-size: 11.5px;
  font-weight: 600;
  padding: 2px 9px;
  border-radius: 999px;
  background: var(--good-soft);
  color: var(--good);
  white-space: nowrap;
}
.quiet-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.btn-quiet {
  min-height: 36px;
  padding: 0 13px;
  border-radius: 10px;
  border: 1px solid var(--line-strong);
  background: var(--surface);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.btn-quiet:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
.btn-quiet:disabled { opacity: 0.5; cursor: default; }
.link-quiet {
  display: inline-flex;
  align-items: center;
  min-height: 36px;
  padding: 0 11px;
  border-radius: 10px;
  color: var(--accent);
  font-size: 13px;
  font-weight: 600;
  text-decoration: none;
}
.link-quiet:hover { background: var(--accent-soft); }

/* Footer */
.hub-footer {
  max-width: 1120px;
  margin: 0 auto;
  padding: 16px 24px 30px;
  border-top: 1px solid var(--line);
  font-size: 12.5px;
  color: var(--muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}

@media (max-width: 520px) {
  .hub-card { padding: 13px 14px; }
  .ask-card { gap: 8px; }
  .ask-input { min-height: 40px; font-size: 14px; padding: 0 11px; }
  .btn-primary { min-height: 40px; padding: 0 14px; font-size: 14px; }
  .hub-chip { min-height: 29px; padding: 3px 10px; font-size: 12px; }
  .crunch-card { gap: 8px; padding: 11px 12px; }
  .crunch-chip { min-height: 31px; padding: 3px 10px; font-size: 12.5px; }
  .crunch-question { min-height: 38px; }
  .crunch-submit { min-height: 40px; }
  .offline-banner { padding: 8px 11px; font-size: 12.5px; line-height: 1.4; }
  .hub-sec-dek { font-size: 13px; }
  .visual-report { width: 76px; height: 76px; }
  .ring-svg { width: 76px; height: 76px; }
  .visual-ask { width: 68px; height: 58px; }
  .crunch-date-row { flex-direction: column; }
  .date-field { justify-content: space-between; }
  .date-input { flex: 1 1 auto; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  * { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
}
"""

HUB_JS = r"""
(function () {
  const CFG = window.__AURA_HUB__ || {};
  const METRIC_LABELS = CFG.metricLabels || {};
  const METRIC_ORDER = CFG.metricOrder || ['sleep', 'activities', 'stress', 'steps', 'heart', 'recovery'];
  const state = {
    preset: '7d',
    metrics: new Set(METRIC_ORDER),
    busy: false,
    history: [],
  };

  const qEl = document.getElementById('mc-ask-question');
  const askForm = document.getElementById('mc-ask-form');
  const askBtn = document.getElementById('mc-ask-submit');
  const recentBtn = document.getElementById('mc-ask-recent');
  const promptChips = Array.from(document.querySelectorAll('.hub-chip-prompt'));
  const presetGroup = document.getElementById('aura-crunch-presets');
  const metricGroup = document.getElementById('aura-crunch-metrics');
  const customDates = document.getElementById('aura-crunch-custom-dates');
  const fromEl = document.getElementById('mc-ask-from');
  const toEl = document.getElementById('mc-ask-to');
  const dateErr = document.getElementById('aura-crunch-date-err');
  const metricsHint = document.getElementById('aura-crunch-metrics-hint');
  const crunchQ = document.getElementById('aura-crunch-question');
  const crunchBtn = document.getElementById('mc-ask-crunch');
  const errEl = document.getElementById('mc-ask-err');
  const resultEl = document.getElementById('mc-ask-result');
  const histWrap = document.getElementById('mc-ask-history');
  const histList = document.getElementById('mc-ask-history-list');
  const histCount = document.getElementById('aura-history-count');
  const debtBtn = document.getElementById('aura-debt-info-btn');
  const debtTip = document.getElementById('aura-debt-tip');
  const refreshBtn = document.getElementById('aura-rebuild-btn');
  const refreshMeta = document.getElementById('aura-refresh-meta');

  if (debtBtn && debtTip) {
    debtBtn.addEventListener('click', () => {
      const open = debtTip.classList.contains('hidden');
      debtTip.classList.toggle('hidden', !open);
      debtBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }

  function showErr(msg) {
    if (!errEl) return;
    errEl.textContent = msg || '';
    errEl.classList.toggle('hidden', !msg);
  }

  function appendBold(parent, text) {
    const parts = String(text || '').split(/(\*\*[^*\n]+\*\*)/g);
    for (const part of parts) {
      if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
        const st = document.createElement('strong');
        st.textContent = part.slice(2, -2);
        parent.appendChild(st);
      } else if (part) {
        parent.appendChild(document.createTextNode(part));
      }
    }
  }

  function renderMarkdownSafe(parent, text) {
    parent.replaceChildren();
    const lines = String(text || '').split(/\r?\n/);
    let ul = null;
    for (const raw of lines) {
      const line = raw.trim();
      if (!line) { ul = null; continue; }
      if (line.startsWith('- ') || line.startsWith('* ')) {
        if (!ul) { ul = document.createElement('ul'); parent.appendChild(ul); }
        const li = document.createElement('li');
        appendBold(li, line.slice(2).trim());
        ul.appendChild(li);
      } else {
        ul = null;
        const p = document.createElement('p');
        appendBold(p, line);
        parent.appendChild(p);
      }
    }
  }

  function validateDates() {
    if (state.preset !== 'custom') {
      if (dateErr) { dateErr.textContent = ''; dateErr.classList.add('hidden'); }
      return true;
    }
    const f = fromEl ? fromEl.value.trim() : '';
    const t = toEl ? toEl.value.trim() : '';
    let msg = '';
    if (!f || !t) msg = 'Choose both From and To dates.';
    else if (f > t) msg = 'From date must be on or before To date.';
    if (dateErr) {
      dateErr.textContent = msg;
      dateErr.classList.toggle('hidden', !msg);
    }
    return !msg;
  }

  function syncButtons() {
    const noMetrics = state.metrics.size === 0;
    const datesOk = validateDates();
    if (askBtn) { askBtn.disabled = state.busy; askBtn.textContent = state.busy ? 'Thinking…' : 'Ask'; }
    if (recentBtn) recentBtn.disabled = state.busy;
    for (const c of promptChips) c.disabled = state.busy;
    if (crunchBtn) crunchBtn.disabled = state.busy || noMetrics || !datesOk;
  }

  function modeLabel(m) {
    if (m === 'crunch') return 'Crunch';
    if (m === 'recent') return 'Weekly check';
    if (m === 'range') return 'Date range';
    return 'Question';
  }

  function renderHistory() {
    if (!histWrap || !histList) return;
    histList.replaceChildren();
    if (!state.history.length) {
      histWrap.classList.add('hidden');
      return;
    }
    histWrap.classList.remove('hidden');
    if (histCount) histCount.textContent = state.history.length + (state.history.length === 1 ? ' saved' : ' saved');
    for (const item of state.history.slice(0, 6)) {
      const det = document.createElement('details');
      det.className = 'history-item';
      const sum = document.createElement('summary');
      const left = document.createElement('span');
      left.textContent = item.label || 'Ask Aura';
      const chip = document.createElement('span');
      chip.className = 'history-mode';
      chip.textContent = modeLabel(item.mode);
      sum.append(left, chip);
      const body = document.createElement('div');
      body.className = 'history-body answer-body';
      renderMarkdownSafe(body, item.answer || '');
      det.append(sum, body);
      histList.appendChild(det);
    }
  }

  function showAnswer(title, answer, meta) {
    if (!resultEl) return;
    resultEl.replaceChildren();
    resultEl.classList.remove('hidden');
    const head = document.createElement('div');
    head.className = 'answer-head';
    const q = document.createElement('div');
    q.className = 'answer-q';
    q.textContent = title;
    const m = document.createElement('span');
    m.className = 'answer-meta';
    m.textContent = meta || '';
    head.append(q, m);
    const body = document.createElement('div');
    body.className = 'answer-body';
    renderMarkdownSafe(body, answer);
    resultEl.append(head, body);
  }

  async function runAsk(payload, displayTitle) {
    if (state.busy) return;
    showErr('');
    if (!CFG.llmConfigured) {
      showAnswer(
        'Connect an AI model to use Ask & Crunch',
        'Aura is running in offline mode. Run **aura setup** in your terminal to connect Anthropic, Gemini, or an OpenAI-compatible local or cloud model.',
        'Offline mode'
      );
      return;
    }
    state.busy = true;
    syncButtons();
    showAnswer(displayTitle, 'Analyzing your local summary…', 'Working');
    try {
      const resp = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (data && data.offline) {
        showAnswer('Connect an AI model to use Ask & Crunch', data.error || 'Run **aura setup** to connect a model.', 'Offline mode');
        return;
      }
      if (!resp.ok || !data.ok) {
        showErr((data && data.error) || ('Request failed (HTTP ' + resp.status + ')'));
        if (resultEl) resultEl.classList.add('hidden');
        return;
      }
      const meta = data.window_start + ' to ' + data.window_end + ' · ' + data.n_rows + ' days · ' + data.elapsed_s + 's';
      showAnswer(displayTitle, data.answer, meta);
      state.history.unshift({
        id: data.id,
        mode: data.mode || payload.mode,
        label: displayTitle,
        answer: data.answer,
        window_start: data.window_start,
        window_end: data.window_end,
      });
      renderHistory();
    } catch (err) {
      showErr('Network error: ' + err.message);
      if (resultEl) resultEl.classList.add('hidden');
    } finally {
      state.busy = false;
      syncButtons();
    }
  }

  if (presetGroup) {
    presetGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.crunch-preset');
      if (!btn) return;
      state.preset = btn.dataset.preset || '7d';
      for (const b of presetGroup.querySelectorAll('.crunch-preset')) {
        const active = b.dataset.preset === state.preset;
        b.classList.toggle('crunch-chip-active', active);
        b.setAttribute('aria-checked', active ? 'true' : 'false');
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
      if (customDates) customDates.classList.toggle('hidden', state.preset !== 'custom');
      syncButtons();
    });
  }

  if (metricGroup) {
    metricGroup.addEventListener('click', (e) => {
      const btn = e.target.closest('.crunch-metric');
      if (!btn) return;
      const key = btn.dataset.metric;
      if (!key) return;
      if (state.metrics.has(key)) state.metrics.delete(key);
      else state.metrics.add(key);
      const active = state.metrics.has(key);
      btn.classList.toggle('crunch-chip-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      if (metricsHint) metricsHint.classList.toggle('hidden', state.metrics.size > 0);
      syncButtons();
    });
  }

  if (fromEl) fromEl.addEventListener('input', syncButtons);
  if (toEl) toEl.addEventListener('input', syncButtons);

  if (askForm) {
    askForm.addEventListener('submit', (e) => {
      e.preventDefault();
      const q = qEl ? qEl.value.trim() : '';
      if (!q) { showErr('Enter a question first.'); return; }
      runAsk({ mode: 'ask', question: q }, q);
    });
  }

  if (recentBtn) {
    recentBtn.addEventListener('click', () => {
      runAsk({ mode: 'recent', question: '' }, 'Summarize my latest week');
    });
  }

  for (const chip of promptChips) {
    chip.addEventListener('click', () => {
      const q = (chip.dataset.question || '').trim();
      if (!q) return;
      if (qEl) qEl.value = q;
      runAsk({ mode: 'ask', question: q }, q);
    });
  }

  if (crunchBtn) {
    crunchBtn.addEventListener('click', () => {
      const ordered = METRIC_ORDER.filter((m) => state.metrics.has(m));
      if (!ordered.length || !validateDates()) { syncButtons(); return; }
      const q = crunchQ ? crunchQ.value.trim() : '';
      const payload = { mode: 'crunch', preset: state.preset, metrics: ordered };
      if (state.preset === 'custom') {
        payload.from = fromEl ? fromEl.value.trim() : '';
        payload.to = toEl ? toEl.value.trim() : '';
      }
      if (q) payload.question = q;
      const pLabel = state.preset === '24h' ? 'Last 24h'
        : state.preset === '7d' ? 'Last 7 days'
        : state.preset === '30d' ? 'Last 30 days'
        : (payload.from + ' to ' + payload.to);
      const mText = ordered.map((m) => METRIC_LABELS[m] || m).join(', ');
      runAsk(payload, 'Crunch: ' + pLabel + ' · ' + mText);
    });
  }

  if (refreshBtn) {
    refreshBtn.addEventListener('click', async () => {
      refreshBtn.disabled = true;
      refreshBtn.textContent = 'Rebuilding…';
      try {
        const resp = await fetch('/api/refresh', { method: 'POST' });
        const data = await resp.json();
        if (refreshMeta && data && data.ok) {
          refreshMeta.textContent = 'Rebuilt at ' + data.rebuilt_at + ' · ' + data.data_rows + ' days';
        }
      } catch (_) {
        if (refreshMeta) refreshMeta.textContent = 'Could not rebuild right now.';
      } finally {
        refreshBtn.disabled = false;
        refreshBtn.textContent = 'Rebuild views';
      }
    });
  }

  fetch('/api/ask/history').then((r) => r.json()).then((d) => {
    if (d && d.ok && Array.isArray(d.items) && d.items.length) {
      state.history = d.items;
      renderHistory();
    }
  }).catch(() => {});

  syncButtons();
})();
"""


def _fmt_display_date(iso_str: str) -> str:
    try:
        d = dt.date.fromisoformat(str(iso_str)[:10])
        return d.strftime("%b ") + str(d.day) + d.strftime(", %Y")
    except ValueError:
        return str(iso_str or "")


def _clean_num(val: Any) -> float | None:
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _svg_debt_ring(debt: float | None, ring_cls: str) -> str:
    r = 38
    circ = 2 * math.pi * r
    if debt is not None:
        clamped = max(0.0, min(100.0, debt))
        readiness = max(8.0, min(100.0, 100.0 - clamped))
        offset = circ * (1.0 - readiness / 100.0)
        num_txt = f"{clamped:.0f}"
        sub_txt = '<text class="ring-sub" x="48" y="64">DEBT</text>'
    else:
        offset = circ * 0.35
        num_txt = "—"
        sub_txt = ""
    return (
        '<svg class="ring-svg" viewBox="0 0 96 96" aria-hidden="true">'
        f'<circle class="ring-track" cx="48" cy="48" r="{r}"/>'
        f'<circle class="ring-arc {html.escape(ring_cls)}" cx="48" cy="48" r="{r}" '
        f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"/>'
        f'<text class="ring-num" x="48" y="50">{html.escape(num_txt)}</text>'
        f"{sub_txt}</svg>"
    )


def _svg_globe_art() -> str:
    return (
        '<svg class="art-svg" viewBox="0 0 180 84" aria-hidden="true">'
        '<circle class="globe-rim" cx="90" cy="42" r="31"/>'
        '<ellipse class="globe-meridian" cx="90" cy="42" rx="14" ry="31"/>'
        '<ellipse class="globe-meridian" cx="90" cy="42" rx="26" ry="11"/>'
        '<line class="globe-meridian" x1="59" y1="42" x2="121" y2="42"/>'
        '<path class="globe-arc" d="M 65 48 Q 88 18 114 34"/>'
        '<path class="globe-arc-cyan" d="M 72 28 Q 95 56 116 49"/>'
        '<circle class="globe-dot" cx="65" cy="48" r="3"/>'
        '<circle class="globe-dot" cx="114" cy="34" r="3"/>'
        '<circle class="globe-dot-cyan" cx="72" cy="28" r="2.4"/>'
        '<circle class="globe-dot-cyan" cx="116" cy="49" r="2.4"/>'
        "</svg>"
    )


def _svg_map_art() -> str:
    return (
        '<svg class="art-svg" viewBox="0 0 180 84" aria-hidden="true">'
        '<path class="map-grid" d="M 14 66 Q 55 50 92 62 T 166 54"/>'
        '<path class="map-grid" d="M 14 24 Q 60 36 105 20 T 166 28"/>'
        '<path class="map-route-alt" d="M 24 60 C 44 58 58 26 88 28 C 118 30 124 58 156 42"/>'
        '<path class="map-route-glow" d="M 28 54 C 46 22 76 18 92 42 C 108 66 132 52 152 24"/>'
        '<path class="map-route" d="M 28 54 C 46 22 76 18 92 42 C 108 66 132 52 152 24"/>'
        '<circle class="globe-dot" cx="28" cy="54" r="3.2"/>'
        '<circle class="globe-dot-cyan" cx="152" cy="24" r="3.2"/>'
        "</svg>"
    )


def _svg_ask_art() -> str:
    return (
        '<svg class="art-svg" viewBox="0 0 96 68" aria-hidden="true">'
        '<path class="ask-wave-area" d="M 8 52 L 8 44 Q 24 38 36 42 T 60 26 T 88 18 L 88 52 Z"/>'
        '<path class="ask-wave" d="M 8 44 Q 24 38 36 42 T 60 26 T 88 18"/>'
        '<circle class="ask-dot" cx="60" cy="26" r="3.5"/>'
        '<circle class="ask-dot" cx="88" cy="18" r="3.5"/>'
        "</svg>"
    )


def render_hub_html(
    cfg: AuraConfig,
    df: pd.DataFrame,
    ctx: dict[str, Any],
    activities: list[dict[str, Any]] | None = None,
    sources_used: list[str] | None = None,
) -> str:
    """Render the self-contained dark-mode Aura Hub page (zero external URLs)."""
    src_list = sources_used or cfg.sources.enabled or ["local"]
    src_label = ", ".join(s.replace("_", " ") for s in src_list)
    llm_provider = (cfg.llm.provider or "none").strip().lower()
    llm_configured = llm_provider != "none"

    if df is not None and not df.empty and "date" in df.columns:
        dates_s = pd.to_datetime(df["date"], errors="coerce").dropna()
        min_date = dates_s.min().strftime("%Y-%m-%d") if not dates_s.empty else dt.date.today().isoformat()
        last_date = dates_s.max().strftime("%Y-%m-%d") if not dates_s.empty else dt.date.today().isoformat()
        default_from = (dates_s.max() - pd.Timedelta(days=6)).strftime("%Y-%m-%d") if not dates_s.empty else last_date
        if default_from < min_date:
            default_from = min_date
        n_days = int(len(df))
    else:
        min_date = last_date = default_from = dt.date.today().isoformat()
        n_days = 0

    rec = (ctx or {}).get("recovery") or {}
    today = rec.get("today") if isinstance(rec, dict) else None
    has_today = isinstance(today, dict) and "band" in today

    debt_val: float | None = None
    trend_val: float | None = None
    if has_today:
        band = str(today.get("band") or "fine").lower()
        info = BAND_COPY.get(band, BAND_COPY["fine"])
        hero_date = _fmt_display_date(str(today.get("date") or last_date))
        hero_headline = info["headline"]
        hero_summary = _humanize_visible(today.get("verdict") or info["summary"])
        tone_cls = info["tone"]
        pill_tone = info["pill_tone"]
        ring_cls = info["ring_cls"]
        band_label = info["label"]
        debt_val = _clean_num(today.get("debt"))
        trend_val = _clean_num(today.get("trend_7d"))
        hero_metrics = today.get("metrics") or []
    else:
        hero_date = _fmt_display_date(last_date)
        hero_headline = "Activity archive ready"
        hero_summary = "Open the report for training load and patterns, or explore your routes in Universe."
        tone_cls = "tone-teal"
        pill_tone = ""
        ring_cls = "band-neutral"
        band_label = "Activities"
        hero_metrics = []

    hero_pills: list[str] = []
    debt_tip_html = ""
    if debt_val is not None:
        hero_pills.append(
            '<div class="debt-pill-wrap">'
            f'<span class="metric-pill {html.escape(pill_tone)}">Sleep debt {debt_val:.0f}/100</span>'
            '<button type="button" class="info-btn" id="aura-debt-info-btn" '
            'aria-expanded="false" aria-controls="aura-debt-tip" aria-label="Explain sleep debt">?</button>'
            "</div>"
        )
        debt_tip_html = (
            '<div class="tooltip-box hidden" id="aura-debt-tip" role="note">'
            "Sleep debt (0–100) tracks accumulated recovery load from sleep, overnight HRV, and resting heart rate. "
            "Lower is better: under 25 is recovered, 25–49 is steady, 50+ is strained."
            "</div>"
        )
    if trend_val is not None:
        tr_int = int(round(trend_val))
        if tr_int < 0:
            hero_pills.append(f'<span class="metric-pill pill-good">Down {abs(tr_int)} pts in 7 days</span>')
        elif tr_int > 0:
            hero_pills.append(f'<span class="metric-pill pill-amber">Up {tr_int} pts in 7 days</span>')
        else:
            hero_pills.append('<span class="metric-pill">Steady over 7 days</span>')

    for m in hero_metrics:
        if m.get("key") in ("hrv", "rhr", "in_bed_h") and _clean_num(m.get("value")) is not None:
            v = float(m["value"])
            nd = int(m.get("nd") or 0)
            unit = str(m.get("unit") or "").strip()
            lab = "HRV" if m["key"] == "hrv" else ("Resting HR" if m["key"] == "rhr" else "In bed")
            u_txt = f" {unit}" if unit else ""
            hero_pills.append(f'<span class="metric-pill">{html.escape(lab)} {v:.{nd}f}{html.escape(u_txt)}</span>')

    hero_pills.append(f'<span class="hub-updated">{n_days:,} days &middot; {html.escape(src_label)}</span>')

    # Universe stats for Explore tiles
    u_payload = build_universe_payload(df, activities or [], privacy_cfg=cfg.privacy)
    u_stats = u_payload.get("stats") or {}
    u_acts = int(u_stats.get("total_acts") or 0)
    u_mi = float(u_stats.get("total_mi") or 0.0)
    u_cities = int(u_stats.get("cities") or 0)
    u_y0 = u_payload.get("y0") or last_date[:4]
    u_y1 = u_payload.get("y1") or last_date[:4]
    u_span = f"{u_y0}" if str(u_y0) == str(u_y1) else f"{u_y0}\u2013{u_y1}"
    u_stat_txt = f"{u_mi:,.0f} mi \u00b7 {u_acts:,} activities" if u_acts else "No activities yet"
    u_sub_txt = f"{u_span} \u00b7 {u_cities} {'city' if u_cities == 1 else 'cities'}" if u_acts else "Add an activity source to explore"
    u_maps_sub = f"{u_cities} routed {'city' if u_cities == 1 else 'cities'} & race HR replay" if u_cities else "Interactive routes and playback"

    report_sub = (
        f"{band_label} \u00b7 sleep debt {debt_val:.0f}/100 \u00b7 vitals & deep insights"
        if debt_val is not None
        else f"{n_days:,} days of insights & charts"
    )

    if llm_configured:
        ask_tile_sub = f"Powered by {llm_provider.title()} \u00b7 compact summary only"
        status_cls = ""
        status_txt = "Ready"
        offline_html = ""
    else:
        ask_tile_sub = "Connect a model in aura setup to unlock Q&A"
        status_cls = " st-offline"
        status_txt = "Offline"
        offline_html = (
            '<div class="offline-banner" id="aura-offline-banner" role="status">'
            "<strong>Connect a model in <code>aura setup</code></strong> — Ask Aura and Crunch are paused because no AI provider is configured "
            "(<code>--llm none</code>). Your report, deep insights, and Universe maps all work 100% offline."
            "</div>"
        )

    priv_txt = "Privacy zones ON" if cfg.privacy.enabled else "Privacy zones OFF"

    metric_chips_html = "".join(
        f'<button type="button" class="hub-chip crunch-chip crunch-metric crunch-chip-active" '
        f'data-metric="{html.escape(k)}" aria-pressed="true">{html.escape(CRUNCH_METRIC_LABELS[k])}</button>'
        for k in CRUNCH_METRIC_GROUPS
    )

    hub_cfg_json = json.dumps(
        {
            "llmConfigured": llm_configured,
            "llmProvider": llm_provider,
            "metricOrder": list(CRUNCH_METRIC_GROUPS.keys()),
            "metricLabels": CRUNCH_METRIC_LABELS,
            "minDate": min_date,
            "maxDate": last_date,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
  <title>Aura — Local Hub</title>
  <style>{HUB_CSS}</style>
</head>
<body>
  <header class="hub-topbar">
    <div class="hub-topbar-inner">
      <div class="hub-brand-row">
        <div class="hub-brand-left">
          <a class="hub-wordmark" href="/">
            <span class="hub-wordmark-dot" aria-hidden="true"></span>
            <span>Aura</span>
          </a>
          <span class="hub-top-status{status_cls}">{html.escape(status_txt)}</span>
        </div>
        <a class="hub-top-link" href="/report">Open report &rarr;</a>
      </div>
      <nav class="hub-sec-nav" aria-label="Page sections">
        <a class="hub-sec-pill" href="#sec-today">Today</a>
        <a class="hub-sec-pill" href="#explore">Explore</a>
        <a class="hub-sec-pill" href="#ask-aura">Ask</a>
        <a class="hub-sec-pill" href="#refresh">Data</a>
      </nav>
    </div>
  </header>

  <main class="hub-main">
    <section class="hub-sec" id="sec-today" aria-label="Today's recovery status">
      <div class="hub-card hub-hero-card {html.escape(tone_cls)}">
        <div class="hub-hero-top">
          <span class="hub-eyebrow">TODAY &middot; {html.escape(hero_date)}</span>
          <span class="hub-updated">Local archive &middot; v{html.escape(__version__)}</span>
        </div>
        <h1 class="hub-hero-headline {html.escape(tone_cls)}">{html.escape(hero_headline)}</h1>
        <p class="hub-hero-summary">{html.escape(hero_summary)}</p>
        <div class="hub-hero-pills">{"".join(hero_pills)}</div>
        {debt_tip_html}
      </div>
    </section>

    <section class="hub-sec" id="explore" aria-label="Explore Aura">
      <div class="hub-sec-head">
        <h2 class="hub-sec-heading">Explore</h2>
        <span class="hub-sec-note">One tap to each view</span>
      </div>
      <div class="explore-grid">
        <a class="hub-tile tile-report" href="/report">
          <div class="tile-visual visual-report">{_svg_debt_ring(debt_val, ring_cls)}</div>
          <div class="tile-body">
            <span class="tile-kicker">LATEST REPORT</span>
            <span class="tile-title">{html.escape(hero_date)}</span>
            <span class="tile-sub">{html.escape(report_sub)}</span>
            <span class="tile-cta">Open report &rarr;</span>
          </div>
        </a>

        <a class="hub-tile tile-universe" href="/universe">
          <div class="tile-visual visual-globe">{_svg_globe_art()}</div>
          <div class="tile-body">
            <span class="tile-kicker">UNIVERSE</span>
            <span class="tile-title">Globe &amp; Story</span>
            <span class="tile-stat">{html.escape(u_stat_txt)}</span>
            <span class="tile-sub">{html.escape(u_sub_txt)}</span>
            <span class="tile-cta">Open Universe &rarr;</span>
          </div>
        </a>

        <a class="hub-tile tile-maps" href="/universe#map">
          <div class="tile-visual visual-map">{_svg_map_art()}</div>
          <div class="tile-body">
            <span class="tile-kicker">ROUTES &amp; HEATMAP</span>
            <span class="tile-title">Maps &amp; Replay</span>
            <span class="tile-sub">{html.escape(u_maps_sub)}</span>
            <span class="tile-cta">Open map &rarr;</span>
          </div>
        </a>

        <a class="hub-tile tile-ask" href="#ask-aura">
          <div class="tile-visual visual-ask">{_svg_ask_art()}</div>
          <div class="tile-body">
            <span class="tile-kicker">Q&amp;A</span>
            <span class="tile-title">Ask Aura</span>
            <span class="tile-sub">{html.escape(ask_tile_sub)}</span>
            <span class="tile-cta">Ask a question &rarr;</span>
          </div>
        </a>
      </div>
    </section>

    <section class="hub-sec" id="ask-aura" aria-label="Ask Aura and Crunch">
      <div class="hub-card ask-card">
        <div class="ask-head">
          <div>
            <h2 class="hub-sec-heading">Ask Aura</h2>
            <p class="hub-sec-dek">Plain-English answers grounded strictly in a compact summary of your local data.</p>
          </div>
        </div>

        {offline_html}

        <form class="ask-form" id="mc-ask-form" novalidate>
          <input type="text" id="mc-ask-question" class="ask-input" maxlength="500" autocomplete="off"
            placeholder="Ask about your sleep, HRV, or runs…" aria-label="Ask Aura a question">
          <button type="submit" id="mc-ask-submit" class="btn-primary">Ask</button>
        </form>

        <div class="chips-row" role="group" aria-label="Suggested questions">
          <button type="button" id="mc-ask-recent" class="hub-chip chip-recent">Summarize my latest week</button>
          <button type="button" class="hub-chip hub-chip-prompt" data-question="How did I sleep this week?">How did I sleep this week?</button>
          <button type="button" class="hub-chip hub-chip-prompt" data-question="Do late bedtimes hurt my HRV?">Do late bedtimes hurt my HRV?</button>
          <button type="button" class="hub-chip hub-chip-prompt" data-question="Am I ready for a long run?">Am I ready for a long run?</button>
        </div>

        <div class="crunch-card" id="aura-crunch-card">
          <div class="crunch-head">
            <span class="crunch-title">Crunch</span>
            <span class="crunch-sub">Pick a time window &amp; data types</span>
          </div>

          <div class="crunch-section">
            <span class="crunch-label" id="aura-crunch-time-label">Window</span>
            <div class="crunch-chips" id="aura-crunch-presets" role="radiogroup" aria-labelledby="aura-crunch-time-label">
              <button type="button" class="hub-chip crunch-chip crunch-preset" data-preset="24h" role="radio" aria-checked="false" aria-pressed="false">Last 24 h</button>
              <button type="button" class="hub-chip crunch-chip crunch-preset crunch-chip-active" data-preset="7d" role="radio" aria-checked="true" aria-pressed="true">Last 7 days</button>
              <button type="button" class="hub-chip crunch-chip crunch-preset" data-preset="30d" role="radio" aria-checked="false" aria-pressed="false">Last 30 days</button>
              <button type="button" class="hub-chip crunch-chip crunch-preset" data-preset="custom" role="radio" aria-checked="false" aria-pressed="false">Custom</button>
            </div>
          </div>

          <div class="crunch-section hidden" id="aura-crunch-custom-dates">
            <div class="crunch-date-row">
              <label class="date-field"><span>From</span>
                <input type="date" id="mc-ask-from" class="date-input" min="{html.escape(min_date)}" max="{html.escape(last_date)}" value="{html.escape(default_from)}">
              </label>
              <label class="date-field"><span>To</span>
                <input type="date" id="mc-ask-to" class="date-input" min="{html.escape(min_date)}" max="{html.escape(last_date)}" value="{html.escape(last_date)}">
              </label>
            </div>
            <div class="crunch-hint hidden" id="aura-crunch-date-err" role="alert"></div>
          </div>

          <div class="crunch-section">
            <span class="crunch-label" id="aura-crunch-metrics-label">Data types</span>
            <div class="crunch-chips" id="aura-crunch-metrics" role="group" aria-labelledby="aura-crunch-metrics-label">
              {metric_chips_html}
            </div>
            <div class="crunch-hint hidden" id="aura-crunch-metrics-hint" role="alert">Pick at least one</div>
          </div>

          <input type="text" id="aura-crunch-question" class="ask-input crunch-question" maxlength="500"
            autocomplete="off" placeholder="Anything specific? (optional)" aria-label="Optional question for Crunch">

          <button type="button" id="mc-ask-crunch" class="btn-primary crunch-submit">Crunch</button>
        </div>

        <div class="hub-err hidden" id="mc-ask-err" role="alert"></div>
        <div class="answer-card hidden" id="mc-ask-result" aria-live="polite"></div>

        <div class="history-wrap hidden" id="mc-ask-history">
          <div class="history-head">
            <span>Recent questions</span>
            <span id="aura-history-count"></span>
          </div>
          <div id="mc-ask-history-list"></div>
        </div>
      </div>
    </section>

    <section class="hub-sec" id="refresh" aria-label="Data and refresh">
      <div class="hub-sec-head">
        <h2 class="quiet-heading">Data &amp; refresh</h2>
      </div>
      <div class="quiet-grid">
        <div class="quiet-card">
          <div class="quiet-top">
            <div>
              <h3 class="quiet-title">Daily health report</h3>
              <div class="quiet-meta" id="aura-refresh-meta">Through {html.escape(last_date)} &middot; {n_days:,} days &middot; {html.escape(src_label)}</div>
            </div>
            <span class="quiet-status">Ready</span>
          </div>
          <div class="quiet-actions">
            <button type="button" id="aura-rebuild-btn" class="btn-quiet">Rebuild views</button>
            <a class="link-quiet" href="/report">Open report</a>
          </div>
        </div>

        <div class="quiet-card">
          <div class="quiet-top">
            <div>
              <h3 class="quiet-title">Activity Universe</h3>
              <div class="quiet-meta">{u_acts:,} activities &middot; {u_mi:,.0f} mi &middot; {html.escape(priv_txt)}</div>
            </div>
            <span class="quiet-status">Local</span>
          </div>
          <div class="quiet-actions">
            <a class="btn-quiet" style="display:inline-flex;align-items:center;text-decoration:none" href="/universe">Open Universe</a>
            <a class="link-quiet" href="/universe#map">Open map</a>
          </div>
        </div>
      </div>
    </section>
  </main>

  <footer class="hub-footer">
    <span>Local-first on 127.0.0.1 &middot; Aura v{html.escape(__version__)}</span>
    <span>Personal analytics tool, not a medical device.</span>
  </footer>

  <script>window.__AURA_HUB__ = {hub_cfg_json};</script>
  <script>{HUB_JS}</script>
</body>
</html>"""


def create_server(
    cfg: AuraConfig,
    creds: CredentialStore,
    df: pd.DataFrame,
    findings: list[Finding],
    ctx: dict[str, Any],
    skipped: list[SkippedModule],
    activities: list[dict[str, Any]],
    sources_used: list[str] | None = None,
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a localhost-only ThreadingHTTPServer serving the Hub, report, Universe, and /api/ask."""
    findings_json = findings_to_json(findings)
    lock = threading.Lock()
    history: list[dict[str, Any]] = []

    def _build_pages() -> dict[str, bytes]:
        hub_bytes = render_hub_html(
            cfg=cfg,
            df=df,
            ctx=ctx,
            activities=activities,
            sources_used=sources_used,
        ).encode("utf-8")
        report_bytes = render_report_html(
            df=df,
            findings=findings,
            ctx=ctx,
            skipped=skipped,
            sources_used=sources_used,
            extra_nav_pill='<a class="nav-pill" href="/">Hub</a>',
            activities=activities,
            privacy_cfg=cfg.privacy,
        ).encode("utf-8")
        universe_bytes = render_universe_standalone_html(
            df=df,
            activities=activities,
            privacy_cfg=cfg.privacy,
            sources_used=sources_used,
        ).encode("utf-8")
        return {"hub": hub_bytes, "report": report_bytes, "universe": universe_bytes}

    pages = _build_pages()
    last_date = df["date"].max().strftime("%Y-%m-%d") if (df is not None and not df.empty and "date" in df.columns) else ""

    class AuraHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            self._send_bytes(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                with lock:
                    raw = pages["hub"]
                self._send_bytes(200, raw, "text/html; charset=utf-8")
                return
            if path in ("/report", "/report/"):
                with lock:
                    raw = pages["report"]
                self._send_bytes(200, raw, "text/html; charset=utf-8")
                return
            if path in ("/universe", "/universe/"):
                with lock:
                    raw = pages["universe"]
                self._send_bytes(200, raw, "text/html; charset=utf-8")
                return
            if path == "/api/health":
                provider = (cfg.llm.provider or "none").strip().lower()
                self._send_json(200, {
                    "ok": True,
                    "version": __version__,
                    "llm_provider": provider,
                    "llm_configured": provider != "none",
                    "sources": sources_used or cfg.sources.enabled,
                    "data_rows": int(len(df)),
                    "last_date": last_date,
                })
                return
            if path == "/api/ask/history":
                with lock:
                    items = list(history)
                self._send_json(200, {"ok": True, "items": items})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/refresh":
                rebuilt = _build_pages()
                with lock:
                    pages.update(rebuilt)
                self._send_json(200, {
                    "ok": True,
                    "rebuilt_at": dt.datetime.now().strftime("%H:%M:%S"),
                    "data_rows": int(len(df)),
                    "last_date": last_date,
                })
                return

            if path != "/api/ask":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return
            if length <= 0 or length > 16_384:
                self._send_json(400, {"ok": False, "error": "Request body empty or too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"ok": False, "error": "JSON body must be an object"})
                return

            mode = str(body.get("mode") or "ask").strip().lower()
            question = str(body.get("question") or "")
            preset = body.get("preset")
            metrics = body.get("metrics")
            date_from = body.get("from")
            date_to = body.get("to")

            if mode not in ("ask", "recent", "range", "crunch"):
                self._send_json(400, {"ok": False, "error": "mode must be one of: ask, recent, range, crunch"})
                return
            if (cfg.llm.provider or "none").strip().lower() == "none":
                self._send_json(200, {
                    "ok": False,
                    "offline": True,
                    "error": "No AI model connected. Run 'aura setup' to connect Anthropic, Gemini, or an OpenAI-compatible model.",
                })
                return

            t0 = time.monotonic()
            try:
                res = ask_aura(
                    cfg=cfg,
                    creds=creds,
                    df=df,
                    activities=activities,
                    findings=findings_json,
                    question=question,
                    mode=mode,
                    date_from=date_from,
                    date_to=date_to,
                    preset=str(preset) if preset is not None else None,
                    metrics=metrics if metrics is not None else None,
                )
                elapsed = round(time.monotonic() - t0, 2)
                item_id = uuid.uuid4().hex[:10]
                label = question.strip() or (
                    "Summarize my latest week"
                    if mode == "recent"
                    else f"{mode.title()}: {res['window_start']} to {res['window_end']}"
                )
                with lock:
                    history.insert(0, {
                        "id": item_id,
                        "mode": mode,
                        "label": label[:120],
                        "answer": res["answer"],
                        "window_start": res["window_start"],
                        "window_end": res["window_end"],
                        "elapsed_s": elapsed,
                    })
                    del history[MAX_HISTORY_ITEMS:]
                self._send_json(200, {"ok": True, "id": item_id, "elapsed_s": elapsed, **res})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except LLMError as exc:
                self._send_json(502, {"ok": False, "error": redact_secrets(str(exc))})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": redact_secrets(f"Server error: {exc}")})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    # Always bind strictly to localhost 127.0.0.1
    return ThreadingHTTPServer(("127.0.0.1", port), AuraHandler)
