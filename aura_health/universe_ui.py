"""Self-contained CSS, HTML markup, and Canvas JS for Aura Universe sections."""
from __future__ import annotations

UNIVERSE_CSS = """
:root {
  --u-bg: #05060a;
  --u-elev: #0b0d14;
  --u-elev2: #121624;
  --u-line: rgba(255, 255, 255, 0.08);
  --u-line-strong: rgba(255, 255, 255, 0.16);
  --u-text: #f3f5fa;
  --u-text2: #a3aec2;
  --u-text3: #68738a;
  --u-accent: #fc4c02;
  --u-cyan: #38bdf8;
  --u-emerald: #3ddc97;
  --u-gold: #facc15;
  --u-rose: #fb7185;
  --u-violet: #a78bfa;
  --u-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  --u-sans: ui-sans-serif, -apple-system, "SF Pro Display", "Segoe UI", Inter, Roboto, sans-serif;
}
body.u-standalone {
  margin: 0;
  background: var(--u-bg);
  color: var(--u-text);
  font-family: var(--u-sans);
  overflow-x: hidden;
  -webkit-font-smoothing: antialiased;
}
.u-topbar {
  position: sticky;
  top: 0;
  z-index: 60;
  background: rgba(5, 6, 10, 0.9);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--u-line);
}
.u-topbar-inner {
  max-width: 960px;
  margin: 0 auto;
  padding: 10px 16px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.u-brand { font-weight: 750; font-size: 16px; display: inline-flex; align-items: center; gap: 7px; color: var(--u-text); }
.u-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--u-accent); box-shadow: 0 0 10px var(--u-accent); }
.u-meta { font-family: var(--u-mono); font-size: 12px; color: var(--u-text2); }
.u-empty { max-width: 680px; margin: 40px auto; padding: 0 16px; }

.aura-universe {
  color: var(--u-text);
  font-family: var(--u-sans);
  width: 100%;
  overflow-x: hidden;
}
.aura-universe *, .aura-universe *::before, .aura-universe *::after { box-sizing: border-box; }
.aura-universe .u-num { font-variant-numeric: tabular-nums; }
.aura-universe .u-mono { font-family: var(--u-mono); }
.u-sec {
  position: relative;
  width: 100%;
  padding: 36px 16px;
  border-top: 1px solid var(--u-line);
  scroll-margin-top: 86px;
}
.u-sec#open {
  padding: 0;
  border-top: none;
  min-height: 540px;
  height: min(86svh, 760px);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  overflow: hidden;
  user-select: none;
  -webkit-user-select: none;
  background: radial-gradient(circle at 50% 45%, #0c1222 0%, #05060a 72%);
  border-radius: 18px;
  border: 1px solid var(--u-line);
}
.u-standalone .u-sec#open {
  border-radius: 0;
  border: none;
  min-height: 520px;
  height: calc(100svh - 46px);
  max-height: 940px;
}

/* Scroll progress bar & desktop section dot-rail */
#u-progress-bar {
  position: fixed;
  top: 0;
  left: 0;
  width: 100%;
  height: 3px;
  z-index: 120;
  background: rgba(255, 255, 255, 0.04);
  pointer-events: none;
}
#u-progress-fill {
  height: 100%;
  width: 0%;
  background: linear-gradient(90deg, var(--u-accent), #ff8a3d);
  box-shadow: 0 0 12px rgba(252, 76, 2, 0.65);
  transition: width 80ms linear;
}
#u-dot-nav { display: none; }
@media (min-width: 1120px) {
  #u-progress-bar { height: 2px; }
  #u-dot-nav {
    display: flex;
    flex-direction: column;
    gap: 10px;
    position: fixed;
    right: 20px;
    top: 50%;
    transform: translateY(-50%);
    z-index: 110;
  }
  #u-dot-nav a {
    position: relative;
    width: 12px;
    height: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-decoration: none;
  }
  #u-dot-nav a::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.24);
    transition: transform 200ms ease, background 200ms ease, box-shadow 200ms ease;
  }
  #u-dot-nav a.active::before {
    background: var(--u-accent);
    transform: scale(1.45);
    box-shadow: 0 0 10px rgba(252, 76, 2, 0.8);
  }
  #u-dot-nav a span {
    position: absolute;
    right: 22px;
    white-space: nowrap;
    font-family: var(--u-mono);
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--u-text2);
    background: rgba(11, 13, 20, 0.94);
    border: 1px solid var(--u-line-strong);
    padding: 4px 9px;
    border-radius: 8px;
    opacity: 0;
    pointer-events: none;
    transform: translateX(6px);
    transition: opacity 160ms ease, transform 160ms ease;
  }
  #u-dot-nav a:hover span, #u-dot-nav a:focus-visible span {
    opacity: 1;
    transform: translateX(0);
  }
}
.u-wrap { max-width: 960px; margin: 0 auto; width: 100%; }
.u-head { margin-bottom: 16px; }
.u-kicker {
  font-family: var(--u-mono);
  font-size: 11.5px;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: var(--u-text3);
  margin: 0 0 6px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.u-kicker span { color: var(--u-accent); font-weight: 700; }
.u-head h2 {
  margin: 0;
  font-size: clamp(23px, 5.8vw, 38px);
  line-height: 1.1;
  font-weight: 750;
  letter-spacing: -0.025em;
  color: var(--u-text);
}
.u-dek { margin: 8px 0 0; font-size: 14.5px; color: var(--u-text2); line-height: 1.5; max-width: 62ch; }
.u-card {
  background: var(--u-elev);
  border: 1px solid var(--u-line);
  border-radius: 16px;
  padding: 14px 16px;
}
.u-btn {
  font-family: var(--u-sans);
  cursor: pointer;
  border: 1px solid var(--u-line-strong);
  background: rgba(255, 255, 255, 0.05);
  color: var(--u-text);
  border-radius: 999px;
  min-height: 36px;
  padding: 6px 13px;
  font-size: 12.5px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  text-decoration: none;
}
.u-btn:hover { background: rgba(255, 255, 255, 0.11); }
.u-btn:disabled { opacity: 0.35; cursor: default; }
.u-btn.active { background: var(--u-accent); border-color: var(--u-accent); color: #fff; }
.u-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--u-mono);
  font-size: 11.5px;
  padding: 3px 9px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid var(--u-line);
  color: var(--u-text2);
}
.u-pdot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

/* Hero Globe */
#globe-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: pan-y; }
/* Circular hit target over the globe: drags inside rotate, swipes outside still scroll the page. */
#globe-hit {
  position: absolute;
  z-index: 2;
  border-radius: 50%;
  touch-action: none;
  cursor: grab;
  -webkit-tap-highlight-color: transparent;
}
#globe-hit.is-dragging { cursor: grabbing; }
.globe-hint {
  align-self: center;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 999px;
  font-family: var(--u-mono);
  font-size: 11px;
  letter-spacing: 0.04em;
  color: var(--u-text2);
  background: rgba(11, 13, 20, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.14);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  pointer-events: none;
  user-select: none;
  transition: opacity 450ms ease, transform 450ms ease;
}
.globe-hint.is-hidden { opacity: 0; transform: translateY(-4px); }
.open-top {
  position: relative;
  z-index: 4;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  padding: 16px 18px 0;
  gap: 12px;
  pointer-events: none;
}
.open-year {
  font-family: var(--u-mono);
  font-size: clamp(32px, 8.2vw, 52px);
  font-weight: 200;
  letter-spacing: -0.04em;
  line-height: 1;
  color: var(--u-text);
}
.open-era {
  margin-top: 6px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--u-mono);
  font-size: 12px;
  color: var(--u-text2);
}
.open-counters { text-align: right; font-family: var(--u-mono); font-size: 12px; color: var(--u-text2); line-height: 1.4; }
.open-counters strong { display: block; font-size: clamp(20px, 5vw, 28px); font-weight: 300; color: var(--u-text); letter-spacing: -0.02em; }
.open-bottom {
  position: relative;
  z-index: 4;
  padding: 20px 18px 18px;
  background: linear-gradient(to top, rgba(5, 6, 10, 0.94) 18%, rgba(5, 6, 10, 0.62) 68%, transparent 100%);
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 8px;
  pointer-events: none;
}
.open-stage-slot {
  position: relative;
  width: 100%;
  max-width: 560px;
  min-height: 98px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.open-live-wrap {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 5px;
  pointer-events: none;
  will-change: opacity;
}
.open-live-inner {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  max-width: 100%;
  transition: opacity 220ms ease;
}
.open-live-era {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-family: var(--u-mono);
  font-size: 11.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  font-weight: 600;
}
.open-live-quote {
  font-size: clamp(16px, 4.4vw, 21px);
  font-weight: 500;
  line-height: 1.28;
  color: var(--u-text);
  max-width: 34ch;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  overflow-wrap: anywhere;
}
.open-live-meta {
  font-family: var(--u-mono);
  font-size: 12px;
  color: var(--u-text2);
}
.open-title-wrap {
  opacity: 0;
  transform: translateY(10px);
  will-change: opacity, transform;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
}
.open-title {
  font-size: clamp(24px, 6vw, 38px);
  font-weight: 800;
  letter-spacing: 0.04em;
  line-height: 1.04;
  background: linear-gradient(180deg, #ffffff 10%, #aeb8cc 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.open-sub { font-size: 13.5px; color: var(--u-text2); letter-spacing: 0.02em; }
.open-facts { font-family: var(--u-mono); font-size: 11.5px; color: var(--u-text2); }
.open-actions {
  margin-top: 2px;
  display: flex;
  gap: 10px;
  align-items: center;
  justify-content: center;
  pointer-events: auto;
}
.open-actions .u-btn {
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  background: rgba(11, 13, 20, 0.76);
  min-height: 38px;
  padding: 6px 16px;
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  .aura-universe *, .aura-universe *::before, .aura-universe *::after,
  #u-progress-fill, #u-dot-nav a::before, #u-dot-nav a span {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
  }
}

/* Numbers */
.num-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
@media (min-width: 680px) { .num-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.num-val { font-size: clamp(24px, 5.5vw, 34px); font-weight: 700; letter-spacing: -0.03em; line-height: 1.1; color: var(--u-text); }
.num-lab { font-family: var(--u-mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--u-text3); margin-top: 6px; }
.num-sub { font-size: 12.5px; color: var(--u-text2); margin-top: 4px; }

/* Eras */
.era-timeline { display: flex; gap: 4px; height: 10px; border-radius: 999px; overflow: hidden; margin-bottom: 14px; background: var(--u-elev2); }
.era-seg { height: 100%; border-radius: 4px; min-width: 14px; }
.era-grid { display: grid; grid-template-columns: 1fr; gap: 10px; }
@media (min-width: 640px) { .era-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.era-card { border-top: 3px solid var(--u-accent); display: flex; flex-direction: column; gap: 6px; }
.era-title { font-size: 16px; font-weight: 700; color: var(--u-text); }
.era-stats { display: flex; flex-wrap: wrap; gap: 6px 12px; font-family: var(--u-mono); font-size: 12px; color: var(--u-text2); }
.era-note { font-size: 13px; color: var(--u-text2); margin-top: 2px; }

/* Map & Replay Shared Stage */
.map-tabs { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }
.stage-box { border-radius: 16px; overflow: hidden; border: 1px solid var(--u-line); background: #060810; }
.canvas-wrap { position: relative; overflow: hidden; }
#map-canvas { display: block; width: 100%; height: min(50vh, 395px); touch-action: pan-y; cursor: crosshair; }
#replay-canvas { display: block; width: 100%; height: min(50vh, 360px); touch-action: pan-y; cursor: grab; }
.zoom-stack { position: absolute; top: 10px; right: 10px; z-index: 4; display: flex; flex-direction: column; gap: 6px; }
.zoom-stack button {
  width: 36px; height: 36px; min-height: 36px; padding: 0; border-radius: 10px; font-size: 17px;
  background: rgba(11, 13, 20, 0.85); border: 1px solid var(--u-line-strong); color: var(--u-text); cursor: pointer;
}
.zoom-stack button:disabled { opacity: 0.35; cursor: default; }
.zoom-badge {
  position: absolute; left: 10px; bottom: 10px; z-index: 4; pointer-events: none;
  font-family: var(--u-mono); font-size: 11px; color: var(--u-text2);
  background: rgba(11, 13, 20, 0.84); border: 1px solid var(--u-line-strong); border-radius: 999px; padding: 3px 9px;
}
.zoom-badge[hidden] { display: none; }
.ctrl-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  padding: 10px 12px; background: var(--u-elev); border-top: 1px solid var(--u-line);
}
.speed-grp {
  display: inline-flex; background: rgba(255,255,255,0.04); border: 1px solid var(--u-line-strong);
  border-radius: 999px; padding: 2px; gap: 1px;
}
.speed-grp button {
  min-height: 30px; min-width: 32px; padding: 0 6px; border: none; background: transparent;
  border-radius: 999px; font-family: var(--u-mono); font-size: 11px; color: var(--u-text2); cursor: pointer;
}
.speed-grp button.active { background: var(--u-accent); color: #fff; }
.scrub-wrap { flex: 1 1 130px; min-width: 110px; display: flex; align-items: center; }
.scrub-wrap input[type="range"] {
  -webkit-appearance: none; appearance: none; width: 100%; height: 28px; background: transparent; cursor: pointer;
}
.scrub-wrap input[type="range"]::-webkit-slider-runnable-track { height: 4px; border-radius: 99px; background: rgba(255,255,255,0.18); }
.scrub-wrap input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none; appearance: none; width: 16px; height: 16px; border-radius: 50%;
  background: var(--u-accent); border: 2px solid #fff; margin-top: -6px;
}
.ctrl-readout { font-family: var(--u-mono); font-size: 11.5px; color: var(--u-text2); white-space: nowrap; }
.map-story { margin-top: 10px; min-height: 62px; display: flex; flex-direction: column; justify-content: center; gap: 6px; }
.map-story-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.map-story-title { font-size: 15px; font-weight: 700; color: var(--u-text); }
.map-story-meta { display: flex; flex-wrap: wrap; gap: 6px 12px; font-family: var(--u-mono); font-size: 12px; color: var(--u-text2); }

/* Calendar */
#cal-canvas { display: block; width: 100%; cursor: pointer; }
.cal-bar {
  margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--u-line);
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
  font-family: var(--u-mono); font-size: 11.5px; color: var(--u-text2);
}
.cal-facts { margin-top: 12px; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
@media (min-width: 680px) { .cal-facts { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.mf-k { font-family: var(--u-mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--u-text3); }
.mf-v { margin-top: 5px; font-size: 14.5px; font-weight: 700; color: var(--u-text); }

/* Fame */
.hof-grid { display: grid; grid-template-columns: 1fr; gap: 10px; }
@media (min-width: 560px) { .hof-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (min-width: 900px) { .hof-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.hof-card { display: flex; flex-direction: column; gap: 8px; }
.hof-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.hof-thumb { height: 105px; border-radius: 10px; background: #060810; border: 1px solid var(--u-line); overflow: hidden; }
.hof-thumb svg { width: 100%; height: 100%; display: block; }
.hof-title { font-size: 15.5px; font-weight: 700; color: var(--u-text); }
.hof-why { font-size: 12.5px; color: var(--u-text2); }

/* Race Splits & Body Tie-In */
.splits-box { margin-top: 10px; }
.body-grid { margin-top: 12px; display: grid; grid-template-columns: 1fr; gap: 10px; }
@media (min-width: 640px) { .body-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.nn-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
.nn-cell { background: var(--u-elev2); border-radius: 10px; padding: 9px 8px; text-align: center; }
.nn-v { font-family: var(--u-mono); font-size: 16px; font-weight: 700; }
.nn-l { font-size: 11.5px; color: var(--u-text2); margin-top: 2px; }
.u-priv-foot {
  max-width: 960px; margin: 0 auto; padding: 14px 16px 24px;
  font-size: 12px; color: var(--u-text3); border-top: 1px solid var(--u-line);
}
@media (min-width: 1200px) {
  .u-topbar-inner, .u-wrap, .u-priv-foot { max-width: 1280px; }
  .u-standalone .u-desktop-pair { max-width: 1280px; margin: 16px auto 0; padding: 0 28px; }
  .u-desktop-pair {
    display: grid;
    grid-template-columns: minmax(0, 1.04fr) minmax(0, 0.96fr);
    gap: 18px;
    align-items: stretch;
  }
  .u-desktop-pair > .u-sec,
  .u-desktop-pair > .u-priv-foot {
    grid-column: 1 / -1;
  }
  .u-desktop-pair > .u-sec#open {
    grid-column: 1;
    grid-row: 1;
    min-height: 620px;
    height: auto;
    border-radius: 18px;
    border: 1px solid var(--u-line);
  }
  .u-desktop-pair > .u-sec#map {
    grid-column: 2;
    grid-row: 1;
    border-top: none;
    padding: 18px 20px;
    background: var(--u-elev);
    border: 1px solid var(--u-line);
    border-radius: 18px;
    display: flex;
    flex-direction: column;
  }
  .u-desktop-pair > .u-sec#map .u-wrap {
    max-width: none;
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
  }
  .u-desktop-pair > .u-sec#map .u-head { margin-bottom: 10px; }
  .u-desktop-pair > .u-sec#map .u-head h2 { font-size: 26px; }
  .u-desktop-pair > .u-sec#map .u-dek { font-size: 13px; margin-top: 4px; }
  .u-desktop-pair > .u-sec#map .map-tabs { margin-bottom: 10px; }
  .u-desktop-pair > .u-sec#map .stage-box { flex: 1 1 auto; display: flex; flex-direction: column; }
  .u-desktop-pair > .u-sec#map .canvas-wrap { flex: 1 1 auto; min-height: 360px; display: flex; }
  .u-desktop-pair > .u-sec#map #map-canvas { height: 100%; min-height: 360px; }
  .u-desktop-pair > .u-sec#numbers { padding: 10px 0 26px; border-top: none; }
}
"""

UNIVERSE_MARKUP = """
<div id="u-progress-bar" aria-hidden="true"><div id="u-progress-fill"></div></div>
<nav id="u-dot-nav" aria-label="Sections"></nav>

<section class="u-sec" id="open">
  <canvas id="globe-canvas"></canvas>
  <div id="globe-hit" aria-hidden="true"></div>
  <div class="open-top">
    <div class="open-odo">
      <div class="open-year u-num" id="open-year"></div>
      <div class="open-era"><span class="u-pdot" id="open-era-dot"></span><span id="open-era-name"></span></div>
    </div>
    <div class="open-counters u-num">
      <strong id="open-miles"></strong>
      <span id="open-acts"></span>
    </div>
  </div>
  <div class="open-bottom">
    <div class="globe-hint" id="globe-hint">drag to spin &middot; pinch to zoom</div>
    <div class="open-stage-slot">
      <div class="open-live-wrap" id="open-live-wrap" aria-live="off">
        <div class="open-live-inner" id="open-live-inner">
          <div class="open-live-era" id="open-live-era"></div>
          <div class="open-live-quote" id="open-live-quote"></div>
          <div class="open-live-meta u-num" id="open-live-meta"></div>
        </div>
      </div>
      <div class="open-title-wrap" id="open-title-wrap">
        <div class="open-title" id="open-title">Aura Universe</div>
        <div class="open-sub" id="open-sub"></div>
        <div class="open-facts u-num" id="open-facts"></div>
      </div>
    </div>
    <div class="open-actions">
      <button type="button" class="u-btn" id="open-replay">&#8634; Replay</button>
      <button type="button" class="u-btn" id="open-skip">Skip &darr;</button>
    </div>
  </div>
</section>

<section class="u-sec" id="numbers">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>01</span> Lifetime totals</p>
      <h2 id="numbers-h2">Distance &amp; scale</h2>
      <p class="u-dek" id="numbers-dek"></p>
    </div>
    <div class="num-grid" id="numbers-grid"></div>
  </div>
</section>

<section class="u-sec" id="eras">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>02</span> Chapters</p>
      <h2>Training eras</h2>
      <p class="u-dek" id="eras-dek"></p>
    </div>
    <div class="era-timeline" id="eras-timeline"></div>
    <div class="era-grid" id="eras-grid"></div>
  </div>
</section>

<section class="u-sec" id="map">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>03</span> Every mile</p>
      <h2>Activity map</h2>
      <p class="u-dek">Switch cities or view the world map. Pinch, scroll, or use +/&minus;/&#10530; to zoom, scrub over time, and tap any route.</p>
    </div>
    <div class="map-tabs" id="map-tabs"></div>
    <div class="stage-box">
      <div class="canvas-wrap">
        <canvas id="map-canvas"></canvas>
        <div class="zoom-stack">
          <button type="button" id="map-zoom-in" aria-label="Zoom in">+</button>
          <button type="button" id="map-zoom-out" aria-label="Zoom out" disabled>&minus;</button>
          <button type="button" id="map-zoom-reset" aria-label="Reset zoom" disabled>&#10530;</button>
        </div>
        <div class="zoom-badge u-num" id="map-zoom-badge" hidden>1&times;</div>
      </div>
      <div class="ctrl-bar">
        <button type="button" class="u-btn" id="map-play">&#9654; Play</button>
        <div class="speed-grp" id="map-speed" role="group" aria-label="Map playback speed">
          <button type="button" data-speed="0.5">0.5&times;</button>
          <button type="button" data-speed="1" class="active">1&times;</button>
          <button type="button" data-speed="2">2&times;</button>
          <button type="button" data-speed="4">4&times;</button>
          <button type="button" data-speed="8">8&times;</button>
        </div>
        <div class="scrub-wrap">
          <input type="range" id="map-slider" min="0" max="1000" step="1" value="1000" aria-label="Map timeline">
        </div>
        <div class="ctrl-readout u-num" id="map-readout"></div>
      </div>
    </div>
    <div class="u-card map-story" id="map-story"></div>
  </div>
</section>

<section class="u-sec" id="calendar">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>04</span> Consistency</p>
      <h2 id="cal-h2">Weekly training heatmap</h2>
      <p class="u-dek">Each cell is one week. Tap any square to inspect weekly mileage.</p>
    </div>
    <div class="u-card">
      <canvas id="cal-canvas"></canvas>
      <div class="cal-bar">
        <span id="cal-readout">Tap any week to inspect mileage.</span>
        <span class="u-mono">Run <span style="color:#fc4c02">&#9632;</span> &middot; Ride <span style="color:#38bdf8">&#9632;</span> &middot; Other <span style="color:#a78bfa">&#9632;</span></span>
      </div>
    </div>
    <div class="cal-facts" id="cal-facts"></div>
  </div>
</section>

<section class="u-sec" id="fame">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>05</span> Hall of fame</p>
      <h2>Best efforts</h2>
      <p class="u-dek">Standout distances, paces, climbs, and efforts detected from your archive.</p>
    </div>
    <div class="hof-grid" id="hof-grid"></div>
  </div>
</section>

<section class="u-sec" id="races">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>06</span> Race HR replay</p>
      <h2 id="race-h2">Effort replay</h2>
      <p class="u-dek" id="race-dek"></p>
    </div>
    <div class="stage-box">
      <div class="canvas-wrap">
        <canvas id="replay-canvas"></canvas>
        <div class="zoom-stack">
          <button type="button" id="replay-zoom-in" aria-label="Zoom in">+</button>
          <button type="button" id="replay-zoom-out" aria-label="Zoom out" disabled>&minus;</button>
          <button type="button" id="replay-zoom-reset" aria-label="Reset zoom" disabled>&#10530;</button>
        </div>
        <div class="zoom-badge u-num" id="replay-zoom-badge" hidden>1&times;</div>
      </div>
      <div class="ctrl-bar">
        <button type="button" class="u-btn" id="replay-play">&#9654; Replay</button>
        <button type="button" class="u-btn" id="replay-follow" aria-pressed="false">&#9678; Follow</button>
        <div class="speed-grp" id="replay-speed" role="group" aria-label="Replay speed">
          <button type="button" data-speed="0.5">0.5&times;</button>
          <button type="button" data-speed="1" class="active">1&times;</button>
          <button type="button" data-speed="2">2&times;</button>
          <button type="button" data-speed="4">4&times;</button>
          <button type="button" data-speed="8">8&times;</button>
        </div>
        <div class="scrub-wrap">
          <input type="range" id="replay-slider" min="0" max="100" step="1" value="100" aria-label="Race replay progress">
        </div>
        <div class="ctrl-readout u-num" id="replay-readout"></div>
      </div>
    </div>
    <div class="u-card splits-box" id="race-splits"></div>
  </div>
</section>

<section class="u-sec" id="body">
  <div class="u-wrap">
    <div class="u-head">
      <p class="u-kicker"><span>07</span> Body tie-in</p>
      <h2>Running &amp; overnight recovery</h2>
      <p class="u-dek" id="body-dek"></p>
    </div>
    <div class="u-card" id="body-chart"></div>
    <div class="body-grid" id="body-cards"></div>
  </div>
</section>

<div class="u-priv-foot">__PRIVACY_NOTE__</div>
"""

UNIVERSE_JS = r"""
(function () {
  const U = window.__AURA_UNIVERSE__;
  if (!U || !U.flags || !U.flags.has_activities) { window.__ready = true; return; }

  const $ = id => document.getElementById(id);
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const dpr = () => Math.min(2, window.devicePixelRatio || 1);
  const fmtInt = n => Math.round(n || 0).toLocaleString('en-US');
  const fmtPace = s => {
    if (!s || !isFinite(s)) return '--:--';
    const r = Math.round(s);
    return `${Math.floor(r / 60)}:${String(r % 60).padStart(2, '0')}`;
  };
  const fmtHMS = s => {
    const r = Math.max(0, Math.round(s || 0));
    const h = Math.floor(r / 3600), m = Math.floor((r % 3600) / 60), sc = r % 60;
    return h ? `${h}:${String(m).padStart(2,'0')}:${String(sc).padStart(2,'0')}` : `${m}:${String(sc).padStart(2,'0')}`;
  };
  const parseDay = iso => {
    const p = String(iso || '').slice(0, 10).split('-').map(Number);
    return (p.length === 3 && p[0]) ? Date.UTC(p[0], p[1] - 1, p[2]) : Date.now();
  };
  const havKm = (a1, o1, a2, o2) => {
    const R = 6371.0088, toR = Math.PI / 180;
    const dp = (a2 - a1) * toR, dl = (o2 - o1) * toR;
    const h = Math.sin(dp / 2) ** 2 + Math.cos(a1 * toR) * Math.cos(a2 * toR) * Math.sin(dl / 2) ** 2;
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(Math.max(0, h))));
  };
  function decodePoly(str, prec) {
    if (!str) return [];
    const pts = [], f = Math.pow(10, prec || 5);
    let i = 0, la = 0, ln = 0;
    while (i < str.length) {
      for (let w = 0; w < 2; w++) {
        let sh = 0, res = 0, b;
        do { b = str.charCodeAt(i++) - 63; res |= (b & 0x1f) << sh; sh += 5; } while (b >= 0x20);
        const d = (res & 1) ? ~(res >> 1) : (res >> 1);
        if (w === 0) la += d; else ln += d;
      }
      pts.push([la / f, ln / f]);
    }
    return pts;
  }
  function hideSec(id) {
    const el = $(id);
    if (el) el.style.display = 'none';
  }

  const ERAS = U.eras || [];
  if (U.flags && U.flags.has_gps && U.flags.has_map) {
    const rootEl = $('universe-root');
    if (rootEl) rootEl.classList.add('u-desktop-pair');
  }
  const ERA_MAP = new Map(ERAS.map(e => [e.k, e]));
  const eraColor = k => (ERA_MAP.get(k) && ERA_MAP.get(k).color) || '#fc4c02';
  const ROUTE_MAP = new Map((U.routes || []).map(r => [r.id, r.p]));
  const ACTS = U.acts || [];
  const STATS = U.stats || {};
  const qs = new URLSearchParams(window.location.search);
  const REDUCED = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const frameParam = qs.has('frame') ? Math.max(0, Math.min(1, parseFloat(qs.get('frame')) || 0)) : null;
  const stillMode = qs.get('still') === '1' || REDUCED;
  const MONTHS_S = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const fmtDate = iso => {
    const p = String(iso || '').slice(0, 10).split('-');
    if (p.length < 3) return iso || '';
    return `${MONTHS_S[parseInt(p[1], 10) - 1] || p[1]} ${parseInt(p[2], 10)}, ${p[0]}`;
  };

  // Top scroll progress bar + right desktop section dot-rail
  (function initChrome() {
    const fill = $('u-progress-fill');
    function updateProg() {
      if (!fill) return;
      const doc = document.documentElement;
      const max = Math.max(1, doc.scrollHeight - window.innerHeight);
      fill.style.width = Math.min(100, Math.max(0, (window.scrollY / max) * 100)).toFixed(2) + '%';
    }
    window.addEventListener('scroll', updateProg, { passive: true });
    updateProg();

    const rail = $('u-dot-nav');
    if (!rail) return;
    const candidates = [
      ['open', 'Globe'], ['map', 'Map'], ['numbers', 'Totals'], ['eras', 'Eras'],
      ['calendar', 'Calendar'], ['fame', 'Best Efforts'], ['races', 'Race Replay'], ['body', 'Body'],
      ['today', 'Today'], ['insights', 'Insights'], ['week', 'Week'], ['details', 'Details']
    ];
    const links = new Map();
    candidates.forEach(([id, label]) => {
      const sec = $(id);
      if (!sec || sec.style.display === 'none') return;
      const a = document.createElement('a');
      a.href = '#' + id;
      a.setAttribute('aria-label', label);
      const sp = document.createElement('span');
      sp.textContent = label;
      a.appendChild(sp);
      rail.appendChild(a);
      links.set(id, a);
    });
    if ('IntersectionObserver' in window && links.size) {
      const obs = new IntersectionObserver(entries => {
        entries.forEach(en => {
          if (en.isIntersecting) {
            links.forEach((a, k) => a.classList.toggle('active', k === en.target.id));
          }
        });
      }, { rootMargin: '-40% 0px -48% 0px' });
      links.forEach((_, id) => { const el = $(id); if (el) obs.observe(el); });
      const first = links.keys().next().value;
      if (first) links.get(first).classList.add('active');
    }
  })();

  function bindSpeed(groupEl, onPick) {
    if (!groupEl) return () => {};
    const btns = [...groupEl.querySelectorAll('button[data-speed]')];
    function pick(val) {
      const target = Number(val) || 1;
      btns.forEach(b => b.classList.toggle('active', Number(b.dataset.speed) === target));
      onPick(target);
    }
    btns.forEach(b => b.addEventListener('click', () => pick(b.dataset.speed)));
    return pick;
  }

  function makePanZoom(cfg) {
    const { canvas, zoomIn, zoomOut, resetBtn, badge, maxZoom = 20, getSize, onDraw, onTap, onPan } = cfg;
    let zoom = 1, panX = 0, panY = 0;
    const ptrs = new Map();
    let dragId = null, sx = 0, sy = 0, spx = 0, spy = 0, moved = false, pinch = null, skipClick = false;

    function clamp() {
      if (zoom <= 1) { panX = 0; panY = 0; return; }
      const [W, H] = getSize();
      const lx = W * 0.5 * (zoom - 1) + W * 0.15, ly = H * 0.5 * (zoom - 1) + H * 0.15;
      panX = Math.max(-lx, Math.min(lx, panX));
      panY = Math.max(-ly, Math.min(ly, panY));
    }
    function sync() {
      if (zoomOut) zoomOut.disabled = zoom <= 1.01;
      if (zoomIn) zoomIn.disabled = zoom >= maxZoom - 0.01;
      if (resetBtn) resetBtn.disabled = zoom <= 1.01 && Math.abs(panX) < 1 && Math.abs(panY) < 1;
      canvas.style.touchAction = zoom > 1 ? 'none' : 'pan-y';
      if (badge) {
        if (zoom <= 1.02) badge.hidden = true;
        else { badge.hidden = false; badge.textContent = (zoom >= 10 ? zoom.toFixed(0) : zoom.toFixed(1).replace(/\.0$/, '')) + '\u00d7'; }
      }
    }
    function zoomAt(nz, cx, cy, isUser) {
      const [W, H] = getSize(), prev = zoom;
      const next = nz <= 1.02 ? 1 : Math.min(maxZoom, Math.max(1, nz));
      if (next === 1) { zoom = 1; panX = 0; panY = 0; }
      else {
        const r = next / prev, ox = cx - W * 0.5, oy = cy - H * 0.5;
        panX = ox - (ox - panX) * r; panY = oy - (oy - panY) * r; zoom = next; clamp();
      }
      if (isUser && onPan && zoom > 1) onPan();
      sync(); onDraw();
    }
    canvas.addEventListener('wheel', ev => {
      const dy = ev.deltaY * (ev.deltaMode === 1 ? 16 : 1);
      if (!dy || (zoom <= 1.01 && dy > 0 && !ev.ctrlKey)) return;
      ev.preventDefault();
      const r = canvas.getBoundingClientRect();
      zoomAt(zoom * Math.exp(-dy * 0.0025), ev.clientX - r.left, ev.clientY - r.top, true);
    }, { passive: false });
    canvas.addEventListener('pointerdown', ev => {
      if (ev.pointerType === 'mouse' && ev.button !== 0) return;
      ptrs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (ptrs.size === 1) {
        moved = false; dragId = ev.pointerId; sx = ev.clientX; sy = ev.clientY; spx = panX; spy = panY;
      } else if (ptrs.size === 2) {
        moved = true; dragId = null;
        const p = [...ptrs.values()], rc = canvas.getBoundingClientRect();
        const d = Math.hypot(p[1].x - p[0].x, p[1].y - p[0].y);
        pinch = { d: Math.max(10, d), mx: (p[0].x + p[1].x) * 0.5 - rc.left, my: (p[0].y + p[1].y) * 0.5 - rc.top, zoom, panX, panY };
        if (onPan) onPan();
      }
    });
    canvas.addEventListener('pointermove', ev => {
      if (!ptrs.has(ev.pointerId)) return;
      ptrs.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (ptrs.size >= 2 && pinch) {
        const [W, H] = getSize(), rc = canvas.getBoundingClientRect(), p = [...ptrs.values()];
        const d = Math.hypot(p[1].x - p[0].x, p[1].y - p[0].y);
        const mx = (p[0].x + p[1].x) * 0.5 - rc.left, my = (p[0].y + p[1].y) * 0.5 - rc.top;
        const nx = Math.max(1, Math.min(maxZoom, pinch.zoom * (d / pinch.d)));
        if (nx <= 1.02) { zoom = 1; panX = 0; panY = 0; }
        else {
          const rt = nx / pinch.zoom;
          panX = (mx - W * 0.5) - ((pinch.mx - W * 0.5) - pinch.panX) * rt;
          panY = (my - H * 0.5) - ((pinch.my - H * 0.5) - pinch.panY) * rt;
          zoom = nx; clamp();
        }
        sync(); onDraw();
      } else if (ptrs.size === 1 && dragId === ev.pointerId) {
        const dx = ev.clientX - sx, dy = ev.clientY - sy;
        if (!moved && Math.hypot(dx, dy) > 6) { moved = true; if (zoom > 1 && onPan) onPan(); }
        if (moved && zoom > 1) { panX = spx + dx; panY = spy + dy; clamp(); onDraw(); }
      }
    });
    const endPtr = ev => {
      ptrs.delete(ev.pointerId);
      if (ptrs.size === 0) {
        if (moved) { skipClick = true; setTimeout(() => { skipClick = false; }, 120); }
        dragId = null; pinch = null; moved = false; sync();
      }
    };
    canvas.addEventListener('pointerup', endPtr);
    canvas.addEventListener('pointercancel', endPtr);
    canvas.addEventListener('click', ev => {
      if (skipClick) { skipClick = false; return; }
      if (!onTap) return;
      const rc = canvas.getBoundingClientRect();
      onTap(ev.clientX - rc.left, ev.clientY - rc.top);
    });
    if (zoomIn) zoomIn.addEventListener('click', () => { const [W, H] = getSize(); zoomAt(zoom * 1.6, W * 0.5, H * 0.5, true); });
    if (zoomOut) zoomOut.addEventListener('click', () => { const [W, H] = getSize(); zoomAt(zoom / 1.6, W * 0.5, H * 0.5, true); });
    if (resetBtn) resetBtn.addEventListener('click', () => { zoom = 1; panX = 0; panY = 0; sync(); onDraw(); });
    sync();
    return {
      getState: () => ({ zoom, panX, panY }),
      setView: (z, px, py) => { zoom = z <= 1.02 ? 1 : Math.min(maxZoom, z); panX = zoom === 1 ? 0 : px; panY = zoom === 1 ? 0 : py; clamp(); sync(); onDraw(); },
      setPan: (px, py) => { if (zoom > 1) { panX = px; panY = py; clamp(); sync(); } },
      zoomAt,
      reset: () => { zoom = 1; panX = 0; panY = 0; sync(); onDraw(); },
      clamp, sync
    };
  }

  // 1. HERO GLOBE (cinematic year-by-year cold open + interactive controls)
  (function initGlobe() {
    const gpsActs = ACTS.filter(a => a[8] != null && a[9] != null);
    if (!gpsActs.length && !(U.land && U.land.length)) { hideSec('open'); return; }
    const canvas = $('globe-canvas'), ctx = canvas.getContext('2d');
    const elYear = $('open-year'), elEraDot = $('open-era-dot'), elEraName = $('open-era-name');
    const elMiles = $('open-miles'), elActs = $('open-acts');
    const elLiveWrap = $('open-live-wrap'), elLiveInner = $('open-live-inner');
    const elLiveEra = $('open-live-era'), elLiveQuote = $('open-live-quote'), elLiveMeta = $('open-live-meta');
    const elTitleWrap = $('open-title-wrap'), skipBtn = $('open-skip');
    const RAD = Math.PI / 180;
    const shortestAngleDelta = (fromDeg, toDeg) => ((toDeg - fromDeg + 540) % 360) - 180;
    const toVec = (la, ln) => { const p = la * RAD, l = ln * RAD; return [Math.cos(p) * Math.sin(l), Math.sin(p), Math.cos(p) * Math.cos(l)]; };
    const rotVec = (v, cL, sL, cP, sP) => {
      const x1 = v[0] * cL - v[2] * sL, z1 = v[0] * sL + v[2] * cL;
      return [x1, v[1] * cP - z1 * sP, v[1] * sP + z1 * cP];
    };
    const landRings = (U.land || []).map(s => decodePoly(s, 2).map(([la, ln]) => toVec(la, ln))).filter(r => r.length > 2);

    const t0 = ACTS.length ? parseDay(ACTS[0][1]) : 0;
    const t1 = ACTS.length ? parseDay(ACTS[ACTS.length - 1][1]) : 1;
    const tSpan = Math.max(1, t1 - t0);

    const cumActs = [];
    const titledActs = [];
    const pts = [];
    const arcs = [];
    let runMi = 0, prevGps = null;
    for (let i = 0; i < ACTS.length; i++) {
      const a = ACTS[i];
      const mi = a[3] || 0;
      runMi += mi;
      const u = tSpan > 1 ? (parseDay(a[1]) - t0) / tSpan : (i / Math.max(1, ACTS.length - 1));
      cumActs.push({ u, y: String(a[1] || '').slice(0, 4), mi: runMi, n: i + 1, era: a[7] });
      const rawTitle = String(a[5] || '').trim();
      const sport = String(a[2] || '').trim();
      if (rawTitle && rawTitle.toLowerCase() !== sport.toLowerCase() && rawTitle.toLowerCase() !== 'workout') {
        titledActs.push({ u, date: a[1], title: rawTitle, era: a[7], mi, sport });
      }
      if (a[8] != null && a[9] != null) {
        const v = toVec(a[8], a[9]);
        const col = eraColor(a[7]);
        pts.push({ u, lat: a[8], lng: a[9], v, col, yr: String(a[1] || '').slice(0, 4), era: ERA_MAP.get(a[7]), mi });
        if (prevGps && havKm(prevGps.lat, prevGps.lng, a[8], a[9]) > 250) {
          arcs.push({ u, v0: prevGps.v, v1: v, col });
        }
        prevGps = { lat: a[8], lng: a[9], v };
      }
    }

    const cLat0 = (U.center && U.center[0]) || 38, cLng0 = (U.center && U.center[1]) || -95;
    // Smooth chronological camera flight path across years/cities settling on U.center
    const CAM_STEPS = 420;
    const camLat = new Float32Array(CAM_STEPS + 1);
    const camLng = new Float32Array(CAM_STEPS + 1);
    let cLatCur = pts.length ? pts[0].lat : cLat0;
    let cLngCur = pts.length ? pts[0].lng : cLng0;
    let gi = 0;
    for (let s = 0; s <= CAM_STEPS; s++) {
      const p = s / CAM_STEPS;
      const prog = Math.min(1, p / 0.91);
      let tgtLat = cLatCur, tgtLng = cLngCur;
      while (gi < pts.length && pts[gi].u <= prog) {
        tgtLat = pts[gi].lat; tgtLng = pts[gi].lng; gi++;
      }
      if (p > 0.86) {
        const k = (p - 0.86) / 0.14;
        tgtLat = tgtLat + (cLat0 - tgtLat) * k;
        tgtLng = tgtLng + shortestAngleDelta(tgtLng, cLng0) * k;
      }
      const ease = p > 0.86 ? 0.16 : 0.085;
      cLatCur += (Math.max(-44, Math.min(54, tgtLat)) - cLatCur) * ease;
      cLngCur += shortestAngleDelta(cLngCur, tgtLng) * ease;
      camLat[s] = cLatCur;
      camLng[s] = cLngCur;
    }

    const openSec = $('open'), hitEl = $('globe-hit'), hintEl = $('globe-hint');
    let W = 400, H = 560, baseR = 180, cx = 200, cy = 270;
    function resize() {
      const r = canvas.getBoundingClientRect(), d = dpr();
      W = Math.max(280, r.width || 400); H = Math.max(360, r.height || 560);
      canvas.width = Math.round(W * d); canvas.height = Math.round(H * d);
      ctx.setTransform(d, 0, 0, d, 0, 0);
      baseR = Math.min(W * 0.43, H * 0.31, 275); cx = W * 0.5; cy = H * (W < 640 ? 0.41 : 0.43);
      if (hitEl) {
        hitEl.style.left = `${(cx - baseR).toFixed(1)}px`;
        hitEl.style.top = `${(cy - baseR).toFixed(1)}px`;
        hitEl.style.width = `${(baseR * 2).toFixed(1)}px`;
        hitEl.style.height = `${(baseR * 2).toFixed(1)}px`;
      }
    }
    let progress = frameParam !== null ? frameParam : (stillMode ? 1.0 : 0.0);
    let playing = false, rafId = 0, lastTs = 0, lastCapSlot = -1, capFadeTimer = 0;
    const PLAY_MS = 10500;
    const CAP_SLOT_P = 0.055;

    $('open-sub').textContent = `${U.y0}\u2013${U.y1} \u00b7 ${fmtInt(STATS.cities || 1)} ${STATS.cities === 1 ? 'city' : 'cities'} \u00b7 ${fmtInt(STATS.countries || 1)} ${STATS.countries === 1 ? 'country' : 'countries'}`;
    $('open-facts').textContent = `${STATS.earth_cmp} around Earth \u00b7 ${STATS.total_hours} hrs`;

    // Camera: 'auto' follows the story, 'user' while dragged/zoomed, 'easing' while gliding back to auto.
    const MIN_LAT = -78, MAX_LAT = 78, MIN_ZOOM = 1, MAX_ZOOM = 4;
    const RESUME_DELAY_MS = 4000, EASE_BACK_MS = 1400;
    let zoom = 1, viewLat = camLat[0], viewLng = camLng[0], cameraMode = 'auto';
    let userInteracting = false, velLng = 0, velLat = 0, lastMoveTs = 0;
    let resumeTimer = 0, easeStart = null, pausedByUser = false, hintDismissed = false;
    const normLng = ln => (((ln % 360) + 540) % 360) - 180;
    const clampLat = la => Math.max(MIN_LAT, Math.min(MAX_LAT, la));
    function autoCam(p) {
      const fs = Math.max(0, Math.min(1, p)) * CAM_STEPS;
      const i0 = Math.min(CAM_STEPS, Math.floor(fs));
      const i1 = Math.min(CAM_STEPS, i0 + 1);
      const frac = fs - i0;
      return {
        lat: camLat[i0] + (camLat[i1] - camLat[i0]) * frac,
        lng: normLng(camLng[i0] + shortestAngleDelta(camLng[i0], camLng[i1]) * frac)
      };
    }

    function setCaptionContent(item) {
      if (!elLiveEra || !elLiveQuote || !elLiveMeta) return;
      if (!item) { elLiveEra.innerHTML = ''; elLiveQuote.textContent = ''; elLiveMeta.textContent = ''; return; }
      const era = ERA_MAP.get(item.era);
      const col = era ? era.color : '#fc4c02';
      elLiveEra.style.color = col;
      elLiveEra.innerHTML = `<span class="u-pdot" style="background:${esc(col)}"></span>${esc(era ? era.name : item.era)}`;
      elLiveQuote.textContent = item.title;
      elLiveMeta.textContent = `${fmtDate(item.date)}${item.mi ? ` \u00b7 ${item.mi.toFixed(1)} mi` : ''}`;
    }

    function updateCaption(p, u, instant) {
      if (!elLiveWrap || !elLiveInner) return;
      const capAlpha = Math.max(0, Math.min(1, (0.78 - p) / 0.10));
      elLiveWrap.style.opacity = capAlpha.toFixed(3);
      if (!titledActs.length || capAlpha <= 0.005) return;
      const slot = Math.floor(p / CAP_SLOT_P);
      if (!instant && slot === lastCapSlot) return;
      lastCapSlot = slot;
      let lo = 0, hi = titledActs.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (titledActs[mid].u <= u) lo = mid; else hi = mid - 1;
      }
      const item = titledActs[lo];
      if (capFadeTimer) { clearTimeout(capFadeTimer); capFadeTimer = 0; }
      if (instant || stillMode) {
        elLiveInner.style.transition = 'none';
        setCaptionContent(item);
        elLiveInner.style.opacity = '1';
      } else {
        elLiveInner.style.transition = 'opacity 140ms ease';
        elLiveInner.style.opacity = '0.15';
        capFadeTimer = setTimeout(() => {
          setCaptionContent(item);
          elLiveInner.style.transition = 'opacity 220ms ease';
          elLiveInner.style.opacity = '1';
          capFadeTimer = 0;
        }, 120);
      }
    }

    function syncSkipLabel() {
      if (!skipBtn) return;
      skipBtn.innerHTML = progress >= 0.96 ? 'Explore &darr;' : 'Skip &darr;';
    }

    function render(p, instantCaption) {
      progress = Math.max(0, Math.min(1, p));
      const u = Math.min(1, progress / 0.91);
      if (cameraMode === 'auto') {
        const a = autoCam(progress);
        viewLat = a.lat; viewLng = a.lng; zoom = 1;
      }
      const R = baseR * zoom;
      const cL = Math.cos(viewLng * RAD), sL = Math.sin(viewLng * RAD);
      const cP = Math.cos(viewLat * RAD), sP = Math.sin(viewLat * RAD);

      ctx.clearRect(0, 0, W, H);
      const halo = ctx.createRadialGradient(cx, cy, R * 0.85, cx, cy, R * 1.32);
      halo.addColorStop(0, 'rgba(56, 189, 248, 0.14)');
      halo.addColorStop(0.55, 'rgba(56, 189, 248, 0.04)');
      halo.addColorStop(1, 'rgba(5, 6, 10, 0)');
      ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(cx, cy, R * 1.32, 0, Math.PI * 2); ctx.fill();

      const sph = ctx.createRadialGradient(cx - R * 0.28, cy - R * 0.28, R * 0.1, cx, cy, R);
      sph.addColorStop(0, '#121b30'); sph.addColorStop(0.72, '#090e1a'); sph.addColorStop(1, '#05070e');
      ctx.fillStyle = sph; ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();

      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
      // Graticule
      ctx.strokeStyle = 'rgba(255,255,255,0.045)'; ctx.lineWidth = 0.8; ctx.beginPath();
      for (let la = -60; la <= 60; la += 30) {
        let down = false;
        for (let ln = -180; ln <= 180; ln += 10) {
          const rv = rotVec(toVec(la, ln), cL, sL, cP, sP);
          if (rv[2] > 0) { const x = cx + rv[0] * R, y = cy - rv[1] * R; if (!down) { ctx.moveTo(x, y); down = true; } else ctx.lineTo(x, y); }
          else down = false;
        }
      }
      for (let ln = -180; ln < 180; ln += 30) {
        let down = false;
        for (let la = -80; la <= 80; la += 8) {
          const rv = rotVec(toVec(la, ln), cL, sL, cP, sP);
          if (rv[2] > 0) { const x = cx + rv[0] * R, y = cy - rv[1] * R; if (!down) { ctx.moveTo(x, y); down = true; } else ctx.lineTo(x, y); }
          else down = false;
        }
      }
      ctx.stroke();

      // Continents: exact z=0 limb-clipped filled & stroked polygons
      ctx.fillStyle = 'rgba(180, 204, 240, 0.09)';
      ctx.strokeStyle = 'rgba(180, 204, 240, 0.22)';
      ctx.lineWidth = 0.85;
      for (let rIdx = 0; rIdx < landRings.length; rIdx++) {
        const ring = landRings[rIdx], m = ring.length;
        const rv = new Array(m);
        let visCount = 0;
        for (let j = 0; j < m; j++) {
          const v = rotVec(ring[j], cL, sL, cP, sP);
          rv[j] = v;
          if (v[2] > 0) visCount++;
        }
        if (visCount === 0) continue;
        if (visCount === m) {
          ctx.beginPath();
          for (let j = 0; j < m; j++) {
            const px = cx + rv[j][0] * R, py = cy - rv[j][1] * R;
            if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.closePath(); ctx.fill(); ctx.stroke();
        } else {
          ctx.beginPath();
          let started = false;
          for (let j = 0; j < m; j++) {
            const a = rv[j], b = rv[(j + 1) % m];
            if (a[2] > 0 && b[2] > 0) {
              if (!started) { ctx.moveTo(cx + a[0] * R, cy - a[1] * R); started = true; }
              ctx.lineTo(cx + b[0] * R, cy - b[1] * R);
            } else if (a[2] > 0 && b[2] <= 0) {
              const t = a[2] / (a[2] - b[2]);
              const ix = a[0] + t * (b[0] - a[0]), iy = a[1] + t * (b[1] - a[1]);
              if (!started) ctx.moveTo(cx + a[0] * R, cy - a[1] * R);
              ctx.lineTo(cx + ix * R, cy - iy * R); started = false;
            } else if (a[2] <= 0 && b[2] > 0) {
              const t = a[2] / (a[2] - b[2]);
              const ix = a[0] + t * (b[0] - a[0]), iy = a[1] + t * (b[1] - a[1]);
              ctx.moveTo(cx + ix * R, cy - iy * R);
              ctx.lineTo(cx + b[0] * R, cy - b[1] * R); started = true;
            }
          }
          ctx.stroke();

          let firstVis = 0;
          while (firstVis < m && rv[firstVis][2] <= 0) firstVis++;
          ctx.beginPath();
          let pen = false, exitAng = null;
          for (let step = 0; step <= m; step++) {
            const a = rv[(firstVis + step) % m], b = rv[(firstVis + step + 1) % m];
            if (a[2] > 0) {
              const px = cx + a[0] * R, py = cy - a[1] * R;
              if (!pen) { ctx.moveTo(px, py); pen = true; } else ctx.lineTo(px, py);
              if (b[2] <= 0) {
                const t = a[2] / (a[2] - b[2]);
                const ix = a[0] + t * (b[0] - a[0]), iy = a[1] + t * (b[1] - a[1]);
                ctx.lineTo(cx + ix * R, cy - iy * R);
                exitAng = Math.atan2(-iy, ix);
              }
            } else if (b[2] > 0 && exitAng !== null) {
              const t = a[2] / (a[2] - b[2]);
              const ix = a[0] + t * (b[0] - a[0]), iy = a[1] + t * (b[1] - a[1]);
              const entryAng = Math.atan2(-iy, ix);
              const da = ((entryAng - exitAng + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
              const segs = Math.max(1, Math.ceil(Math.abs(da) / (0.14 / Math.sqrt(zoom))));
              for (let k = 1; k <= segs; k++) {
                const ang = exitAng + da * (k / segs);
                ctx.lineTo(cx + Math.cos(ang) * R, cy + Math.sin(ang) * R);
              }
              exitAng = null;
            }
          }
          ctx.closePath(); ctx.fill();
        }
      }
      ctx.restore();

      ctx.strokeStyle = 'rgba(148, 195, 255, 0.24)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();

      // Strictly clip arcs & glowing dots inside the globe disc
      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, R - 0.5, 0, Math.PI * 2); ctx.clip();
      ctx.globalCompositeOperation = 'lighter';
      ctx.lineCap = 'round';

      // Great-circle travel arcs (front hemisphere z > 0, limb-faded, trail bloom)
      for (let i = 0; i < arcs.length; i++) {
        const a = arcs[i];
        if (a.u > u) break;
        const age = u - a.u;
        const baseAlpha = progress >= 0.96 ? 0.24 : (age < 0.22 ? 0.28 + (1 - age / 0.22) * 0.62 : 0.20);
        const dot = Math.max(-1, Math.min(1, a.v0[0]*a.v1[0] + a.v0[1]*a.v1[1] + a.v0[2]*a.v1[2]));
        const om = Math.acos(dot);
        if (om < 0.002) continue;
        const sinOm = Math.sin(om);
        ctx.strokeStyle = a.col;
        ctx.lineWidth = progress >= 0.96 ? 1.3 : 1.9;
        let prevRv = null;
        for (let k = 0; k <= 26; k++) {
          const f = k / 26, w0 = Math.sin((1 - f) * om) / sinOm, w1 = Math.sin(f * om) / sinOm;
          const rv = rotVec([w0*a.v0[0]+w1*a.v1[0], w0*a.v0[1]+w1*a.v1[1], w0*a.v0[2]+w1*a.v1[2]], cL, sL, cP, sP);
          if (prevRv && (prevRv[2] > 0 || rv[2] > 0)) {
            let xA = prevRv[0], yA = prevRv[1], zA = prevRv[2];
            let xB = rv[0], yB = rv[1], zB = rv[2];
            if (zA > 0 && zB <= 0) { const t = zA / (zA - zB); xB = xA + t*(xB - xA); yB = yA + t*(yB - yA); zB = 0; }
            else if (zA <= 0 && zB > 0) { const t = zA / (zA - zB); xA = xA + t*(xB - xA); yA = yA + t*(yB - yA); zA = 0; }
            const limbFade = Math.min(1, Math.pow(Math.max(0, (zA + zB) * 0.5), 0.6) * 1.15);
            const segAlpha = baseAlpha * limbFade;
            if (segAlpha > 0.01) {
              ctx.globalAlpha = segAlpha;
              ctx.beginPath(); ctx.moveTo(cx + xA * R, cy - yA * R); ctx.lineTo(cx + xB * R, cy - yB * R); ctx.stroke();
            }
          }
          prevRv = rv;
        }
      }

      const isPhone = W < 640;
      const dotScale = 1 + (zoom - 1) * 0.2;
      const coreR = (isPhone ? 2.1 : 2.4) * dotScale;
      const haloR = (isPhone ? 6.0 : 7.4) * dotScale;
      let latestPt = null;
      for (let i = 0; i < pts.length; i++) {
        const pt = pts[i];
        if (pt.u > u) break;
        const rv = rotVec(pt.v, cL, sL, cP, sP);
        if (rv[2] <= 0) continue;
        const x = cx + rv[0] * R, y = cy - rv[1] * R;
        const zFade = Math.min(1, Math.pow(rv[2], 0.45) * 1.08);
        const isFresh = (u - pt.u) < 0.04 && progress < 0.96;
        ctx.fillStyle = pt.col;
        ctx.globalAlpha = (isFresh ? 0.30 : 0.14) * zFade;
        ctx.beginPath(); ctx.arc(x, y, isFresh ? haloR * 1.3 : haloR, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = (isFresh ? 0.96 : 0.52) * zFade;
        ctx.beginPath(); ctx.arc(x, y, isFresh ? coreR * 1.35 : coreR, 0, Math.PI * 2); ctx.fill();
        latestPt = { x, y, col: pt.col, zFade };
      }

      // Pulsing beacon on the leading visible activity
      if (latestPt) {
        const pulse = 0.5 + 0.5 * Math.sin(progress * Math.PI * 44);
        const ringR = (isPhone ? 6.5 : 8) + pulse * (isPhone ? 6.5 : 8);
        ctx.fillStyle = '#ffffff';
        ctx.globalAlpha = 0.95 * latestPt.zFade;
        ctx.beginPath(); ctx.arc(latestPt.x, latestPt.y, isPhone ? 2.6 : 3.0, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = latestPt.col;
        ctx.globalAlpha = (0.82 - 0.35 * pulse) * latestPt.zFade;
        ctx.lineWidth = 1.7;
        ctx.beginPath(); ctx.arc(latestPt.x, latestPt.y, ringR, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.restore();

      // Update year-by-year HUD odometer
      if (progress >= 0.99) {
        const lastEra = ERAS.length ? ERAS[ERAS.length - 1] : null;
        elYear.textContent = U.y0 === U.y1 ? String(U.y0) : `${U.y0}\u2013${U.y1}`;
        elEraDot.style.background = lastEra ? lastEra.color : '#fc4c02';
        elEraName.textContent = lastEra ? lastEra.name : '';
        elMiles.textContent = `${fmtInt(STATS.total_mi)} mi`;
        elActs.textContent = `${fmtInt(ACTS.length)} activities`;
      } else {
        let lo = 0, hi = cumActs.length - 1;
        while (lo < hi) {
          const mid = (lo + hi + 1) >> 1;
          if (cumActs[mid].u <= u) lo = mid; else hi = mid - 1;
        }
        const cur = cumActs[lo] || { y: String(U.y0), mi: 0, n: 0, era: ERAS[0] && ERAS[0].k };
        const era = ERA_MAP.get(cur.era);
        elYear.textContent = cur.y;
        elEraDot.style.background = era ? era.color : '#fc4c02';
        elEraName.textContent = era ? era.name : `${U.y0}\u2013${U.y1}`;
        elMiles.textContent = `${fmtInt(cur.mi)} mi`;
        elActs.textContent = `${fmtInt(cur.n)} activities`;
      }

      updateCaption(progress, u, !!instantCaption);
      if (elTitleWrap) {
        const titleAlpha = Math.max(0, Math.min(1, (progress - 0.74) / 0.16));
        elTitleWrap.style.opacity = titleAlpha.toFixed(3);
        elTitleWrap.style.transform = `translateY(${((1 - titleAlpha) * 10).toFixed(1)}px)`;
      }
      syncSkipLabel();
    }

    const hasInertia = () => !userInteracting && Math.hypot(velLng, velLat) >= 0.0015;
    const needsLoop = () => playing || hasInertia() || cameraMode === 'easing';
    function ensureLoop() {
      if (needsLoop() && !rafId) { lastTs = 0; rafId = requestAnimationFrame(tick); }
    }
    function tick(ts) {
      rafId = 0;
      if (!needsLoop()) return;
      const dt = lastTs ? Math.min(80, ts - lastTs) : 16;
      lastTs = ts;
      if (playing) {
        progress = Math.min(1, progress + dt / PLAY_MS);
        if (progress >= 1) playing = false;
      }
      if (hasInertia()) {
        viewLng = normLng(viewLng + velLng * dt);
        viewLat = clampLat(viewLat + velLat * dt);
        if (viewLat <= MIN_LAT || viewLat >= MAX_LAT) velLat = 0;
        const decay = Math.pow(0.925, dt / 16.667);
        velLng *= decay; velLat *= decay;
        if (!hasInertia()) { velLng = 0; velLat = 0; }
      }
      if (cameraMode === 'easing' && easeStart) {
        const t = Math.min(1, (performance.now() - easeStart.ts) / easeStart.duration);
        const k = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
        const a = autoCam(progress);
        viewLat = easeStart.lat + (a.lat - easeStart.lat) * k;
        viewLng = normLng(easeStart.lng + normLng(a.lng - easeStart.lng) * k);
        zoom = easeStart.zoom + (1 - easeStart.zoom) * k;
        if (t >= 1) { cameraMode = 'auto'; easeStart = null; }
      }
      render(progress);
      if (needsLoop()) rafId = requestAnimationFrame(tick);
    }

    // --- User interaction: drag to rotate (with inertia), pinch / wheel zoom, double-tap reset ---
    const activePointers = new Map();
    let dragId = null, startX = 0, startY = 0, prevX = 0, prevY = 0, dragMoved = false, hadPinch = false;
    let pinchStart = null;
    let lastTapTs = 0, lastTapX = 0, lastTapY = 0, lastResetTs = 0;
    const isControl = t => t && t.closest && t.closest('.open-actions, button, a');
    const clampZoom = z => (z <= 1.015 ? 1 : Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z)));

    if (hintEl && window.matchMedia && window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
      hintEl.textContent = 'drag to spin \u00b7 scroll to zoom';
    }
    function dismissHint() {
      if (hintDismissed) return;
      hintDismissed = true;
      if (hintEl) { hintEl.classList.add('is-hidden'); hintEl.setAttribute('aria-hidden', 'true'); }
    }
    function cancelResume() {
      if (resumeTimer) { clearTimeout(resumeTimer); resumeTimer = 0; }
      easeStart = null;
    }
    function beginUserControl() {
      cancelResume();
      if (playing) { playing = false; pausedByUser = true; }
      cameraMode = 'user';
    }
    function beginEaseBack(durationMs, resumeStory) {
      velLng = 0; velLat = 0;
      easeStart = { ts: performance.now(), lat: viewLat, lng: viewLng, zoom, duration: durationMs };
      cameraMode = 'easing';
      if (resumeStory && progress < 1 && !stillMode) { playing = true; pausedByUser = false; }
      ensureLoop();
    }
    function scheduleResume() {
      cancelResume();
      if (stillMode) return;
      resumeTimer = setTimeout(() => {
        resumeTimer = 0;
        if (userInteracting) return;
        beginEaseBack(EASE_BACK_MS, pausedByUser);
      }, RESUME_DELAY_MS);
    }
    function resetView() {
      dismissHint();
      cancelResume();
      velLng = 0; velLat = 0;
      lastResetTs = performance.now();
      if (stillMode) { cameraMode = 'auto'; zoom = 1; render(progress); return; }
      beginEaseBack(280, pausedByUser);
    }
    function applyDragDelta(dx, dy, dtMs) {
      const degPerPx = 180 / (Math.PI * Math.max(40, baseR * zoom));
      const dLng = -dx * degPerPx, dLat = dy * degPerPx;
      viewLng = normLng(viewLng + dLng);
      viewLat = clampLat(viewLat + dLat);
      if (dtMs > 0 && dtMs < 120) {
        const iLng = Math.max(-0.25, Math.min(0.25, dLng / dtMs));
        const iLat = Math.max(-0.25, Math.min(0.25, dLat / dtMs));
        velLng = velLng * 0.45 + iLng * 0.55;
        velLat = velLat * 0.45 + iLat * 0.55;
      }
    }
    function localXY(clientX, clientY) {
      const rc = canvas.getBoundingClientRect();
      return [clientX - rc.left, clientY - rc.top];
    }
    function isInsideDisc(clientX, clientY, pointerType) {
      const [mx, my] = localXY(clientX, clientY);
      const hitR = pointerType === 'touch' ? baseR : Math.max(baseR, baseR * zoom);
      return Math.hypot(mx - cx, my - cy) <= hitR;
    }
    // Block the browser's own pinch-zoom only when a two-finger gesture targets the globe.
    function touchOnGlobe(touches) {
      if (activePointers.size > 0) return true;
      for (let i = 0; i < touches.length; i++) {
        if (isInsideDisc(touches[i].clientX, touches[i].clientY, 'touch')) return true;
      }
      return false;
    }
    const blockPinch = ev => { if (ev.touches.length >= 2 && touchOnGlobe(ev.touches)) ev.preventDefault(); };
    openSec.addEventListener('touchstart', blockPinch, { passive: false });
    openSec.addEventListener('touchmove', blockPinch, { passive: false });

    openSec.addEventListener('pointerdown', ev => {
      if (ev.pointerType === 'mouse' && ev.button !== 0) return;
      if (isControl(ev.target)) return;
      if (activePointers.size === 0 && !isInsideDisc(ev.clientX, ev.clientY, ev.pointerType)) return;
      if (ev.pointerType === 'mouse') ev.preventDefault(); // no text selection while dragging
      activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      beginUserControl();
      userInteracting = true;
      if (hitEl) hitEl.classList.add('is-dragging');
      try { openSec.setPointerCapture(ev.pointerId); } catch (_) {}
      if (activePointers.size === 1) {
        hadPinch = false; dragMoved = false; pinchStart = null;
        dragId = ev.pointerId;
        startX = prevX = ev.clientX; startY = prevY = ev.clientY;
        velLng = 0; velLat = 0;
        lastMoveTs = performance.now();
      } else if (activePointers.size >= 2) {
        hadPinch = true; dragMoved = true; dragId = null;
        velLng = 0; velLat = 0;
        dismissHint();
        const p = [...activePointers.values()];
        const dist = Math.hypot(p[1].x - p[0].x, p[1].y - p[0].y);
        pinchStart = { dist: Math.max(10, dist), zoom, midX: (p[0].x + p[1].x) * 0.5, midY: (p[0].y + p[1].y) * 0.5 };
      }
    });

    openSec.addEventListener('pointermove', ev => {
      if (!activePointers.has(ev.pointerId)) return;
      activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (activePointers.size >= 2 && pinchStart) {
        const p = [...activePointers.values()];
        const dist = Math.hypot(p[1].x - p[0].x, p[1].y - p[0].y);
        const midX = (p[0].x + p[1].x) * 0.5, midY = (p[0].y + p[1].y) * 0.5;
        zoom = clampZoom(pinchStart.zoom * (dist / pinchStart.dist));
        const mdx = midX - pinchStart.midX, mdy = midY - pinchStart.midY;
        if (mdx || mdy) applyDragDelta(mdx, mdy, 0);
        pinchStart.midX = midX; pinchStart.midY = midY;
        render(progress);
      } else if (activePointers.size === 1 && dragId === ev.pointerId) {
        const dx = ev.clientX - prevX, dy = ev.clientY - prevY;
        if (!dx && !dy) return;
        if (Math.hypot(ev.clientX - startX, ev.clientY - startY) > 3) { dragMoved = true; dismissHint(); }
        const now = performance.now();
        const dtMs = Math.max(4, now - lastMoveTs);
        lastMoveTs = now; prevX = ev.clientX; prevY = ev.clientY;
        applyDragDelta(dx, dy, dtMs);
        render(progress);
      }
    });

    function endPointer(ev) {
      if (!activePointers.has(ev.pointerId)) return;
      activePointers.delete(ev.pointerId);
      if (activePointers.size === 1 && pinchStart) {
        // Pinch -> one finger left: continue as a plain drag from where it is.
        const [[remId, remPt]] = activePointers.entries();
        pinchStart = null; dragId = remId;
        prevX = remPt.x; prevY = remPt.y;
        velLng = 0; velLat = 0;
        lastMoveTs = performance.now();
        return;
      }
      if (activePointers.size !== 0) return;
      userInteracting = false;
      if (hitEl) hitEl.classList.remove('is-dragging');
      dragId = null; pinchStart = null;
      if (ev.type === 'pointerup' && ev.pointerType === 'touch' && !dragMoved && !hadPinch) {
        const [mx, my] = localXY(ev.clientX, ev.clientY);
        if (Math.hypot(mx - cx, my - cy) <= Math.max(baseR, baseR * zoom) * 1.05) {
          const now = Date.now();
          if (now - lastTapTs < 320 && Math.hypot(mx - lastTapX, my - lastTapY) < 38) {
            lastTapTs = 0; hadPinch = false; dragMoved = false;
            resetView();
            return;
          }
          lastTapTs = now; lastTapX = mx; lastTapY = my;
        }
      }
      if (performance.now() - lastMoveTs > 90 || !dragMoved || hadPinch) { velLng = 0; velLat = 0; }
      else ensureLoop();
      scheduleResume();
      hadPinch = false; dragMoved = false;
    }
    openSec.addEventListener('pointerup', endPointer);
    openSec.addEventListener('pointercancel', endPointer);

    // Wheel over the globe zooms in/out (ctrl+wheel = trackpad pinch works anywhere in the hero).
    // At 1x, scrolling down falls through so the page still scrolls.
    openSec.addEventListener('wheel', ev => {
      if (isControl(ev.target)) return;
      if (!ev.ctrlKey && !isInsideDisc(ev.clientX, ev.clientY, 'mouse')) return;
      const dy = ev.deltaY * (ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? 100 : 1);
      if (!dy) return;
      if (zoom <= 1.01 && dy > 0 && !ev.ctrlKey) return;
      ev.preventDefault();
      dismissHint();
      beginUserControl();
      const factor = ev.ctrlKey ? Math.exp(-dy * 0.01) : Math.max(0.75, Math.min(1.35, Math.exp(-dy * 0.0022)));
      zoom = clampZoom(zoom * factor);
      velLng = 0; velLat = 0;
      render(progress);
      scheduleResume();
    }, { passive: false });

    openSec.addEventListener('dblclick', ev => {
      if (isControl(ev.target)) return;
      if (performance.now() - lastResetTs < 400) return;
      if (!isInsideDisc(ev.clientX, ev.clientY, 'mouse')) return;
      ev.preventDefault();
      resetView();
    });

    $('open-replay').addEventListener('click', () => {
      cancelResume();
      pausedByUser = false; velLng = 0; velLat = 0;
      cameraMode = 'auto'; zoom = 1;
      playing = true; progress = 0; lastCapSlot = -1;
      render(0, true);
      ensureLoop();
    });
    if (skipBtn) {
      skipBtn.addEventListener('click', () => {
        if (progress < 0.96) {
          cancelResume();
          playing = false; pausedByUser = false;
          velLng = 0; velLat = 0; cameraMode = 'auto'; zoom = 1;
          render(1, true);
        } else {
          const tgt = $('numbers');
          if (tgt) tgt.scrollIntoView({ behavior: stillMode ? 'auto' : 'smooth', block: 'start' });
        }
      });
    }
    resize();
    render(progress, true);
    if (!stillMode && frameParam === null) {
      playing = true; ensureLoop();
    }
    window.addEventListener('resize', () => { resize(); render(progress); });
    window.__globeCtrl = {
      render,
      stop: () => { playing = false; cancelResume(); if (rafId) cancelAnimationFrame(rafId); rafId = 0; },
      getState: () => ({ progress, playing, cameraMode, viewLat, viewLng, zoom, cx, cy, baseR, hintDismissed })
    };
  })();

  // 2. NUMBERS
  (function initNumbers() {
    const cards = [
      [fmtInt(STATS.total_mi) + ' mi', 'Total distance', `${fmtInt(STATS.total_km)} km across ${fmtInt(STATS.total_acts)} activities`],
      [STATS.earth_cmp, 'Around Earth', '24,901 mi equatorial circumference'],
      [fmtInt(STATS.total_hours) + ' hrs', 'Time moving', `${fmtInt(STATS.total_runs)} runs (${fmtInt(STATS.run_mi)} mi)`],
      [`${STATS.cities || 0} / ${STATS.countries || 0}`, 'Cities / Countries', `${fmtInt(STATS.total_elev_ft)} ft climbed (${STATS.everests}x Everest)`],
    ];
    $('numbers-dek').textContent = `${fmtInt(STATS.total_acts)} activities from ${U.y0} to ${U.y1} (${STATS.marathons} marathon equivalents).`;
    $('numbers-grid').innerHTML = cards.map(([v, l, s]) =>
      `<div class="u-card"><div class="num-val u-num">${esc(v)}</div><div class="num-lab">${esc(l)}</div><div class="num-sub">${esc(s)}</div></div>`
    ).join('');
  })();

  // 3. ERAS
  (function initEras() {
    if (!ERAS.length) { hideSec('eras'); return; }
    $('eras-dek').textContent = `Auto-detected ${ERAS.length} training ${ERAS.length === 1 ? 'chapter' : 'chapters'} from location and volume shifts.`;
    const tot = Math.max(1, ERAS.reduce((s, e) => s + (e.acts || 1), 0));
    $('eras-timeline').innerHTML = ERAS.map(e =>
      `<div class="era-seg" style="flex:${Math.max(1, e.acts || 1)} 1 0;background:${esc(e.color)}" title="${esc(e.name)}"></div>`
    ).join('');
    $('eras-grid').innerHTML = ERAS.map(e => `
      <div class="u-card era-card" style="border-top-color:${esc(e.color)}">
        <div class="era-title">${esc(e.name)}</div>
        <div class="era-stats u-num">
          <span>${fmtInt(e.miles)} mi</span>
          <span>${fmtInt(e.acts)} acts</span>
          ${e.avg_pace_s ? `<span>${fmtPace(e.avg_pace_s)}/mi</span>` : ''}
        </div>
        <div class="era-note">${esc(e.note)}</div>
      </div>
    `).join('');
  })();

  // 4. EVERY-MILE MAP
  (function initMap() {
    if (!U.flags.has_map) { hideSec('map'); return; }
    const regions = U.regions || [];
    const tabs = regions.map(r => ({ key: String(r.metro), label: r.name, n: r.n, reg: r }));
    tabs.push({ key: 'world', label: 'World', n: STATS.gps_acts || ACTS.length, reg: null });
    let activeKey = tabs[0].key;

    $('map-tabs').innerHTML = tabs.map(t =>
      `<button type="button" class="u-btn${t.key === activeKey ? ' active' : ''}" data-key="${esc(t.key)}">${esc(t.label)} <span class="u-mono" style="opacity:.7">${fmtInt(t.n)}</span></button>`
    ).join('');

    const canvas = $('map-canvas'), ctx = canvas.getContext('2d');
    const slider = $('map-slider'), readout = $('map-readout'), story = $('map-story'), playBtn = $('map-play');
    const mercY = la => 0.5 * Math.log((1 + Math.sin(Math.max(-85, Math.min(85, la)) * Math.PI / 180)) / (1 - Math.sin(Math.max(-85, Math.min(85, la)) * Math.PI / 180)));

    const regCache = new Map(), coastCache = new Map();
    function getItems(reg) {
      if (regCache.has(reg.metro)) return regCache.get(reg.metro);
      const items = [];
      ACTS.forEach(a => {
        if (a[10] !== reg.metro) return;
        const segs = ROUTE_MAP.get(a[0]);
        if (!segs || !segs.length) return;
        let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
        const mSegs = segs.map(s => decodePoly(s, 5).map(([la, ln]) => {
          const mx = ln * Math.PI / 180, my = mercY(la);
          if (mx < x0) x0 = mx; if (mx > x1) x1 = mx; if (my < y0) y0 = my; if (my > y1) y1 = my;
          return [mx, my];
        })).filter(p => p.length > 1);
        if (mSegs.length) items.push({ a, t: parseDay(a[1]), col: eraColor(a[7]), mSegs, box: [x0, y0, x1, y1] });
      });
      regCache.set(reg.metro, items);
      return items;
    }
    function getCoast(reg) {
      if (coastCache.has(reg.metro)) return coastCache.get(reg.metro);
      const c = (reg.coast || []).map(s => decodePoly(s, 4)).filter(p => p.length > 1);
      coastCache.set(reg.metro, c);
      return c;
    }
    const worldLand = (U.land || []).map(s => decodePoly(s, 2)).filter(p => p.length > 2);
    const worldPts = ACTS.filter(a => a[8] != null && a[9] != null).map(a => ({ a, t: parseDay(a[1]), la: a[8], ln: a[9], col: eraColor(a[7]) }));

    let W = 380, H = 400, curFrac = 1, speed = 1, playing = false, rafId = 0, lastTs = 0, minT = 0, maxT = 1, selectedId = null, hitCache = [];
    const pz = makePanZoom({
      canvas, zoomIn: $('map-zoom-in'), zoomOut: $('map-zoom-out'), resetBtn: $('map-zoom-reset'), badge: $('map-zoom-badge'),
      maxZoom: 20, getSize: () => [W, H], onDraw: draw, onTap: handleTap
    });

    function activeTab() { return tabs.find(t => t.key === activeKey) || tabs[0]; }
    function resetSlider() {
      const tab = activeTab(), arr = tab.reg ? getItems(tab.reg) : worldPts;
      minT = arr.length ? arr[0].t : parseDay(U.y0 + '-01-01');
      maxT = arr.length ? arr[arr.length - 1].t : parseDay(U.y1 + '-12-31');
      curFrac = 1; slider.value = '1000';
    }
    function resize() {
      const r = canvas.getBoundingClientRect(), d = dpr();
      W = Math.max(280, r.width || 380); H = Math.max(260, r.height || 400);
      canvas.width = Math.round(W * d); canvas.height = Math.round(H * d);
      ctx.setTransform(d, 0, 0, d, 0, 0); pz.clamp(); pz.sync();
    }
    function showStory(a) {
      if (!a) {
        story.innerHTML = `<div class="map-story-meta">Tap any glowing route on the map to highlight it and inspect details.</div>`;
        return;
      }
      const era = ERA_MAP.get(a[7]);
      const mi = a[3] || 0, sec = a[4] || 0;
      const pace = (a[12] && mi > 0.25 && sec > 0) ? `${fmtPace(sec / mi)}/mi` : '';
      story.innerHTML = `
        <div class="map-story-head">
          <span class="u-pill"><span class="u-pdot" style="background:${esc(era ? era.color : '#fc4c02')}"></span>${esc(era ? era.name : a[7])}</span>
          <span class="map-story-title">${esc(a[5])} &middot; ${esc(a[1])}</span>
        </div>
        <div class="map-story-meta u-num">
          <span>${mi.toFixed(2)} mi</span><span>${fmtHMS(sec)}</span>
          ${pace ? `<span>${esc(pace)}</span>` : ''}
          ${a[6] ? `<span>${Math.round(a[6])} bpm</span>` : ''}
        </div>`;
    }
    function handleTap(mx, my) {
      let best = null, bestD = 18;
      for (const it of hitCache) {
        if (it.pt) {
          const d = Math.hypot(mx - it.pt[0], my - it.pt[1]);
          if (d < bestD) { bestD = d; best = it.a; }
        } else if (it.segs && mx >= it.box[0] - 12 && mx <= it.box[2] + 12 && my >= it.box[1] - 12 && my <= it.box[3] + 12) {
          for (const seg of it.segs) {
            for (let i = 1; i < seg.length; i++) {
              const [x1, y1] = seg[i - 1], [x2, y2] = seg[i];
              const dx = x2 - x1, dy = y2 - y1, l2 = dx*dx + dy*dy;
              const t = l2 > 0 ? Math.max(0, Math.min(1, ((mx - x1)*dx + (my - y1)*dy) / l2)) : 0;
              const d = Math.hypot(mx - (x1 + t*dx), my - (y1 + t*dy));
              if (d < bestD) { bestD = d; best = it.a; }
            }
          }
        }
      }
      selectedId = best ? best[0] : null;
      showStory(best);
      draw();
    }
    function draw() {
      const tab = activeTab(), { zoom, panX, panY } = pz.getState();
      ctx.clearRect(0, 0, W, H); ctx.fillStyle = '#060810'; ctx.fillRect(0, 0, W, H);
      hitCache = [];
      const span = Math.max(1, maxT - minT), curT = minT + curFrac * span, showAll = curFrac >= 0.999;

      if (!tab.reg) {
        const pad = 16;
        const proj = (la, ln) => {
          const bx = pad + ((ln + 180) / 360) * (W - pad * 2);
          const by = pad + ((78 - Math.max(-58, Math.min(78, la))) / 136) * (H - pad * 2);
          return [W * 0.5 + (bx - W * 0.5) * zoom + panX, H * 0.5 + (by - H * 0.5) * zoom + panY];
        };
        ctx.strokeStyle = 'rgba(180, 204, 240, 0.18)'; ctx.lineWidth = 0.8;
        worldLand.forEach(ring => {
          ctx.beginPath(); let prevLn = null;
          for (let i = 0; i < ring.length; i++) {
            const [la, ln] = ring[i], [x, y] = proj(la, ln);
            if (i === 0 || (prevLn !== null && Math.abs(ln - prevLn) > 170)) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            prevLn = ln;
          }
          ctx.stroke();
        });
        const shown = showAll ? worldPts : worldPts.filter(p => p.t <= curT);
        ctx.save(); ctx.globalCompositeOperation = 'lighter';
        let totMi = 0;
        shown.forEach(it => {
          totMi += (it.a[3] || 0);
          const [x, y] = proj(it.la, it.ln);
          if (x < -12 || x > W + 12 || y < -12 || y > H + 12) return;
          hitCache.push({ a: it.a, pt: [x, y] });
          ctx.fillStyle = it.col;
          ctx.globalAlpha = 0.20; ctx.beginPath(); ctx.arc(x, y, 5.5, 0, Math.PI * 2); ctx.fill();
          ctx.globalAlpha = 0.72; ctx.beginPath(); ctx.arc(x, y, 2.3, 0, Math.PI * 2); ctx.fill();
        });
        ctx.restore();
        readout.textContent = `${fmtInt(shown.length)} starts \u00b7 ${fmtInt(totMi)} mi`;
        return;
      }

      const reg = tab.reg, [la0, ln0, la1, ln1] = reg.bbox;
      const mx0 = ln0 * Math.PI / 180, mx1 = ln1 * Math.PI / 180, my0 = mercY(la0), my1 = mercY(la1);
      const scale = Math.min(W / Math.max(1e-6, mx1 - mx0), H / Math.max(1e-6, my1 - my0)) * 0.88 * zoom;
      const midX = (mx0 + mx1) * 0.5, midY = (my0 + my1) * 0.5;
      const proj = (la, ln) => [W * 0.5 + (ln * Math.PI / 180 - midX) * scale + panX, H * 0.5 - (mercY(la) - midY) * scale + panY];

      ctx.strokeStyle = 'rgba(180, 206, 240, 0.22)'; ctx.lineWidth = 1; ctx.beginPath();
      getCoast(reg).forEach(line => line.forEach(([la, ln], idx) => { const [x, y] = proj(la, ln); if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }));
      ctx.stroke();

      const all = getItems(reg), shown = showAll ? all : all.filter(it => it.t <= curT);
      ctx.save(); ctx.globalCompositeOperation = 'lighter'; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      let totMi = 0, selEntry = null;
      const dens = Math.min(1, 11 / Math.sqrt(Math.max(1, all.length)));
      for (const it of shown) {
        totMi += (it.a[3] || 0);
        const s0x = W*0.5 + (it.box[0] - midX)*scale + panX, s1x = W*0.5 + (it.box[2] - midX)*scale + panX;
        const s0y = H*0.5 - (it.box[3] - midY)*scale + panY, s1y = H*0.5 - (it.box[1] - midY)*scale + panY;
        const isSel = it.a[0] === selectedId;
        if (!isSel && (s1x < -16 || s0x > W + 16 || s1y < -16 || s0y > H + 16)) continue;
        const pSegs = [], p2d = new Path2D();
        for (const seg of it.mSegs) {
          const pp = [];
          for (let j = 0; j < seg.length; j++) {
            const x = W*0.5 + (seg[j][0] - midX)*scale + panX, y = H*0.5 - (seg[j][1] - midY)*scale + panY;
            pp.push([x, y]); if (j === 0) p2d.moveTo(x, y); else p2d.lineTo(x, y);
          }
          pSegs.push(pp);
        }
        ctx.strokeStyle = it.col;
        ctx.lineWidth = 3.5; ctx.globalAlpha = Math.min(0.4, dens * 0.14); ctx.stroke(p2d);
        ctx.lineWidth = 1.2; ctx.globalAlpha = Math.min(0.95, dens * 0.65); ctx.stroke(p2d);
        const entry = { a: it.a, segs: pSegs, box: [s0x, s0y, s1x, s1y] };
        hitCache.push(entry);
        if (isSel) selEntry = entry;
      }
      ctx.restore();
      if (selEntry) {
        ctx.save(); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.6; ctx.shadowColor = 'rgba(255,255,255,0.85)'; ctx.shadowBlur = 10;
        ctx.beginPath();
        selEntry.segs.forEach(s => s.forEach(([x, y], j) => j === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
        ctx.stroke(); ctx.restore();
      }
      const dIso = showAll && shown.length ? shown[shown.length - 1].a[1] : new Date(curT).toISOString().slice(0, 10);
      readout.textContent = `${fmtInt(shown.length)} routes \u00b7 ${fmtInt(totMi)} mi \u00b7 ${dIso.slice(0, 7)}`;
    }

    function stop() { playing = false; playBtn.textContent = '\u25b6 Play'; if (rafId) { cancelAnimationFrame(rafId); rafId = 0; } }
    function tick(ts) {
      if (!playing) return;
      if (!lastTs) lastTs = ts;
      const dt = Math.min(80, ts - lastTs); lastTs = ts;
      curFrac = Math.min(1, curFrac + (dt / 9000) * speed);
      slider.value = String(Math.round(curFrac * 1000));
      draw();
      if (curFrac < 1) rafId = requestAnimationFrame(tick); else stop();
    }
    playBtn.addEventListener('click', () => {
      if (playing) { stop(); return; }
      if (curFrac >= 0.999) { curFrac = 0; slider.value = '0'; }
      playing = true; lastTs = 0; playBtn.textContent = '\u23f8 Pause'; rafId = requestAnimationFrame(tick);
    });
    slider.addEventListener('input', () => { stop(); curFrac = parseInt(slider.value, 10) / 1000; draw(); });
    const setSpeed = bindSpeed($('map-speed'), s => { speed = s; });
    $('map-tabs').addEventListener('click', ev => {
      const btn = ev.target.closest('button[data-key]');
      if (!btn) return;
      stop(); activeKey = btn.dataset.key; selectedId = null;
      [...$('map-tabs').querySelectorAll('button')].forEach(b => b.classList.toggle('active', b === btn));
      pz.reset(); resetSlider(); showStory(null); draw();
    });

    resize(); resetSlider(); showStory(null); draw();
    window.addEventListener('resize', () => { resize(); draw(); });
    window.__mapCtrl = {
      selectTab: k => { const b = $('map-tabs').querySelector(`button[data-key="${k}"]`); if (b) b.click(); },
      setFrac: f => { stop(); curFrac = Math.max(0, Math.min(1, f)); slider.value = String(Math.round(curFrac * 1000)); draw(); },
      setZoom: z => pz.setView(z, 0, 0),
      setSpeed: s => setSpeed(s),
      selectFirst: () => { if (hitCache.length) { selectedId = hitCache[0].a[0]; showStory(hitCache[0].a); draw(); } },
      getState: () => ({ activeKey, curFrac, ...pz.getState(), routesShown: hitCache.length })
    };
  })();

  // 5. CALENDAR HEATMAP
  (function initCalendar() {
    const heat = U.heat || {}, yrs = Object.keys(heat).sort();
    if (!yrs.length) { hideSec('calendar'); return; }
    $('cal-h2').textContent = `Every week since ${yrs[0]}`;
    const canvas = $('cal-canvas'), ctx = canvas.getContext('2d'), readout = $('cal-readout');
    let sel = null, lay = {};
    function cellCol(r, b, o) {
      if (!r && !b && !o) return '#111521';
      if (!r && !b && o > 0) return `rgba(167,139,250,${Math.min(0.85, 0.3 + o * 0.18).toFixed(2)})`;
      const ri = Math.min(1, r / 35), bi = Math.min(1, b / 120), tot = Math.max(0.01, ri + bi);
      const wr = ri / tot, wb = bi / tot, a = Math.min(1, 0.24 + Math.max(ri, bi) * 0.76);
      return `rgba(${Math.round(252*wr + 56*wb)},${Math.round(76*wr + 189*wb)},${Math.round(2*wr + 248*wb)},${a.toFixed(2)})`;
    }
    function draw() {
      const pw = Math.max(270, canvas.parentElement.clientWidth - 28), compact = pw < 420;
      const lblW = compact ? 34 : 42, topH = 18, colStep = (pw - lblW) / 52, rowStep = Math.max(colStep, compact ? 13 : 15);
      const cw = Math.max(3.5, colStep - (colStep < 7 ? 1 : 2)), ch = Math.max(5, rowStep - 2), H = Math.ceil(topH + yrs.length * rowStep + 4);
      lay = { lblW, topH, colStep, rowStep, cw, ch };
      const d = dpr(); canvas.style.height = H + 'px'; canvas.width = Math.round(pw * d); canvas.height = Math.round(H * d);
      ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, pw, H);
      ctx.fillStyle = '#68738a'; ctx.font = `10.5px ${getComputedStyle(document.body).fontFamily}`; ctx.textBaseline = 'top';
      ['J','F','M','A','M','J','J','A','S','O','N','D'].forEach((m, i) => ctx.fillText(m, lblW + (i * 52 / 12) * colStep, 1));
      yrs.forEach((yr, yi) => {
        const y = topH + yi * rowStep;
        ctx.fillStyle = '#7b879e'; ctx.textBaseline = 'middle'; ctx.fillText(yr, 0, y + ch * 0.5);
        const row = heat[yr];
        for (let wi = 0; wi < 52; wi++) {
          const x = lblW + wi * colStep;
          ctx.fillStyle = cellCol(row.run[wi] || 0, row.ride[wi] || 0, row.other[wi] || 0);
          ctx.fillRect(x, y, cw, ch);
          if (sel && sel.yi === yi && sel.wi === wi) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.4; ctx.strokeRect(x - 0.5, y - 0.5, cw + 1, ch + 1); }
        }
      });
    }
    canvas.addEventListener('click', ev => {
      const r = canvas.getBoundingClientRect(), wi = Math.floor((ev.clientX - r.left - lay.lblW) / lay.colStep), yi = Math.floor((ev.clientY - r.top - lay.topH) / lay.rowStep);
      if (yi >= 0 && yi < yrs.length && wi >= 0 && wi < 52) {
        sel = { yi, wi }; const yr = yrs[yi], row = heat[yr];
        readout.textContent = `${yr} \u00b7 Wk ${wi + 1}: ${(row.run[wi] || 0).toFixed(1)} mi run \u00b7 ${(row.ride[wi] || 0).toFixed(1)} mi ride`;
        draw();
      }
    });
    const cf = U.cal_facts || {};
    $('cal-facts').innerHTML = [
      ['Longest gap', cf.longest_gap], ['Daily streak', cf.streak_any],
      ['Run streak', cf.streak_run], ['Weekly streak', cf.week_streak]
    ].filter(([, v]) => v).map(([k, v]) => `<div class="u-card"><div class="mf-k">${esc(k)}</div><div class="mf-v u-num">${esc(v)}</div></div>`).join('');
    draw();
    window.addEventListener('resize', draw);
    window.__calCtrl = {
      selectPeak: () => {
        let best = { yi: 0, wi: 0, v: -1 };
        yrs.forEach((yr, yi) => heat[yr].run.forEach((v, wi) => { if (v > best.v) best = { yi, wi, v }; }));
        sel = { yi: best.yi, wi: best.wi };
        const yr = yrs[best.yi], row = heat[yr];
        readout.textContent = `${yr} \u00b7 Wk ${best.wi + 1}: ${(row.run[best.wi] || 0).toFixed(1)} mi run`;
        draw();
      }
    };
  })();

  // 6. HALL OF FAME
  (function initFame() {
    const fame = U.fame || [];
    if (!fame.length) { hideSec('fame'); return; }
    function miniSvg(segs) {
      const pts = (segs || []).flatMap(s => decodePoly(s, 5));
      if (pts.length < 2) return `<svg viewBox="0 0 200 100"><text x="100" y="54" text-anchor="middle" fill="#68738a" font-size="11">No GPS route</text></svg>`;
      let minLa = 1e9, maxLa = -1e9, minLn = 1e9, maxLn = -1e9;
      pts.forEach(([la, ln]) => { if (la < minLa) minLa = la; if (la > maxLa) maxLa = la; if (ln < minLn) minLn = ln; if (ln > maxLn) maxLn = ln; });
      const cosL = Math.cos(((minLa + maxLa) * 0.5) * Math.PI / 180), dx = Math.max(1e-5, (maxLn - minLn) * cosL), dy = Math.max(1e-5, maxLa - minLa);
      const W = 220, H = 105, pad = 12, sc = Math.min((W - pad*2)/dx, (H - pad*2)/dy), ox = (W - dx*sc)*0.5, oy = (H - dy*sc)*0.5;
      const paths = segs.map(s => {
        const dec = decodePoly(s, 5);
        return dec.map(([la, ln], i) => `${i === 0 ? 'M' : 'L'}${(ox + (ln - minLn)*cosL*sc).toFixed(1)},${(H - oy - (la - minLa)*sc).toFixed(1)}`).join('');
      }).filter(Boolean);
      return `<svg viewBox="0 0 ${W} ${H}">${paths.map(d => `<path d="${d}" fill="none" stroke="rgba(252,76,2,0.35)" stroke-width="5" stroke-linecap="round"/><path d="${d}" fill="none" stroke="#fc4c02" stroke-width="1.8" stroke-linecap="round"/>`).join('')}</svg>`;
    }
    $('hof-grid').innerHTML = fame.map(f => `
      <div class="u-card hof-card">
        <div class="hof-top"><span class="u-pill">${esc(f.badge)}</span><span class="u-mono" style="font-size:11.5px;color:var(--u-text3)">${esc(f.date)}</span></div>
        <div class="hof-thumb">${miniSvg(f.segs)}</div>
        <div class="hof-title">${esc(f.title)}</div>
        <div class="hof-why">${esc(f.why)}</div>
        <div class="era-stats u-num">
          <span>${Number(f.miles || 0).toFixed(2)} mi</span>
          <span>${fmtHMS((f.min || 0) * 60)}</span>
          ${f.pace_s ? `<span>${fmtPace(f.pace_s)}/mi</span>` : ''}
          ${f.avg_hr ? `<span>${Math.round(f.avg_hr)} bpm</span>` : ''}
        </div>
      </div>
    `).join('');
  })();

  // 7. RACE HR REPLAY
  (function initRace() {
    const race = U.race;
    if (!race || !race.track || !race.track.length) { hideSec('races'); return; }
    $('race-h2').textContent = race.name || 'Race HR replay';
    $('race-dek').textContent = `${race.date} \u00b7 ${race.miles.toFixed(2)} mi \u00b7 ${fmtHMS(race.moving_sec)}${race.avg_hr ? ` \u00b7 ${Math.round(race.avg_hr)} bpm avg` : ''}`;

    const track = race.track, valid = track.filter(Boolean);
    if (valid.length < 2) { hideSec('races'); return; }
    let minLa = 1e9, maxLa = -1e9, minLn = 1e9, maxLn = -1e9;
    valid.forEach(p => { if (p[0] < minLa) minLa = p[0]; if (p[0] > maxLa) maxLa = p[0]; if (p[1] < minLn) minLn = p[1]; if (p[1] > maxLn) maxLn = p[1]; });
    const cosLat = Math.cos(((minLa + maxLa) * 0.5) * Math.PI / 180);

    const canvas = $('replay-canvas'), ctx = canvas.getContext('2d');
    const slider = $('replay-slider'), readout = $('replay-readout'), playBtn = $('replay-play'), followBtn = $('replay-follow');
    slider.max = String(track.length - 1); slider.value = String(track.length - 1);
    let W = 380, H = 300, idx = track.length - 1, playing = false, speed = 1, follow = false, rafId = 0, lastTs = 0;

    function hrColor(hr) {
      const t = Math.max(0, Math.min(1, ((hr || 145) - 125) / 50));
      if (t < 0.33) return '#38bdf8'; if (t < 0.6) return '#3ddc97'; if (t < 0.82) return '#facc15'; return '#fc4c02';
    }
    function baseProj() {
      const pad = 26, dx = Math.max(1e-5, (maxLn - minLn) * cosLat), dy = Math.max(1e-5, maxLa - minLa);
      const sc = Math.min((W - pad * 2) / dx, (H - pad * 2) / dy), ox = (W - dx * sc) * 0.5, oy = (H - dy * sc) * 0.5;
      return { basePx: ln => ox + (ln - minLn) * cosLat * sc, basePy: la => H - (oy + (la - minLa) * sc) };
    }
    function interp(at) {
      const i0 = Math.max(0, Math.min(track.length - 1, Math.floor(at))), i1 = Math.min(track.length - 1, i0 + 1), f = Math.max(0, Math.min(1, at - i0));
      const a = track[i0], b = track[i1];
      if (a && b) return { la: a[0]+(b[0]-a[0])*f, ln: a[1]+(b[1]-a[1])*f, hr: (a[2]||145)+((b[2]||a[2]||145)-(a[2]||145))*f, mi: (a[3]||0)+((b[3]||0)-(a[3]||0))*f };
      for (let k = i0; k >= 0; k--) if (track[k]) return { la: track[k][0], ln: track[k][1], hr: track[k][2]||145, mi: track[k][3]||0 };
      return { la: valid[0][0], ln: valid[0][1], hr: valid[0][2]||145, mi: valid[0][3]||0 };
    }
    const pz = makePanZoom({
      canvas, zoomIn: $('replay-zoom-in'), zoomOut: $('replay-zoom-out'), resetBtn: $('replay-zoom-reset'), badge: $('replay-zoom-badge'),
      maxZoom: 20, getSize: () => [W, H],
      onPan: () => { if (follow) { follow = false; followBtn.classList.remove('active'); } },
      onDraw: () => { applyFollow(); draw(); }
    });
    function applyFollow() {
      if (!follow) return;
      const { zoom } = pz.getState(); if (zoom <= 1.01) return;
      const cur = interp(idx), { basePx, basePy } = baseProj();
      pz.setPan(-(basePx(cur.ln) - W * 0.5) * zoom, -(basePy(cur.la) - H * 0.5) * zoom);
    }
    function resize() {
      const r = canvas.getBoundingClientRect(), d = dpr();
      W = Math.max(280, r.width || 380); H = Math.max(220, r.height || 300);
      canvas.width = Math.round(W * d); canvas.height = Math.round(H * d);
      ctx.setTransform(d, 0, 0, d, 0, 0); pz.clamp(); pz.sync();
    }
    function draw() {
      ctx.clearRect(0, 0, W, H); ctx.fillStyle = '#060810'; ctx.fillRect(0, 0, W, H);
      const { zoom, panX, panY } = pz.getState(), { basePx, basePy } = baseProj();
      const px = ln => W * 0.5 + (basePx(ln) - W * 0.5) * zoom + panX;
      const py = la => H * 0.5 + (basePy(la) - H * 0.5) * zoom + panY;

      ctx.strokeStyle = 'rgba(255,255,255,0.16)'; ctx.lineWidth = 2; ctx.lineCap = 'round'; ctx.beginPath();
      let down = false;
      for (let i = 0; i < track.length; i++) {
        const p = track[i]; if (!p) { down = false; continue; }
        if (!down) { ctx.moveTo(px(p[1]), py(p[0])); down = true; } else ctx.lineTo(px(p[1]), py(p[0]));
      }
      ctx.stroke();

      ctx.lineWidth = 3.2;
      const wIdx = Math.floor(idx);
      for (let i = 1; i <= wIdx; i++) {
        const a = track[i - 1], b = track[i]; if (!a || !b) continue;
        ctx.strokeStyle = hrColor(b[2]); ctx.beginPath(); ctx.moveTo(px(a[1]), py(a[0])); ctx.lineTo(px(b[1]), py(b[0])); ctx.stroke();
      }
      const cur = interp(idx), rx = px(cur.ln), ry = py(cur.la), col = hrColor(cur.hr);
      ctx.save(); ctx.fillStyle = col; ctx.globalAlpha = 0.30; ctx.beginPath(); ctx.arc(rx, ry, 11, 0, Math.PI * 2); ctx.fill(); ctx.restore();
      ctx.save(); ctx.fillStyle = '#fff'; ctx.shadowColor = col; ctx.shadowBlur = 12; ctx.beginPath(); ctx.arc(rx, ry, 5, 0, Math.PI * 2); ctx.fill(); ctx.restore();

      const splits = race.splits || [], sp = splits[Math.min(splits.length - 1, Math.max(0, Math.floor(cur.mi)))];
      readout.textContent = `Mi ${cur.mi.toFixed(1)} \u00b7 ${Math.round(cur.hr)} bpm${sp ? ` \u00b7 ${fmtPace(sp.pace_s)}/mi` : ''}`;

      // HR Legend top-left
      const lg = ctx.createLinearGradient(12, 0, 110, 0);
      lg.addColorStop(0, '#38bdf8'); lg.addColorStop(0.35, '#3ddc97'); lg.addColorStop(0.7, '#facc15'); lg.addColorStop(1, '#fc4c02');
      ctx.fillStyle = lg; ctx.fillRect(12, 12, 98, 6);
      ctx.fillStyle = '#8b95aa'; ctx.font = '10px ui-monospace,monospace'; ctx.textBaseline = 'top';
      ctx.textAlign = 'left'; ctx.fillText('125', 12, 21); ctx.textAlign = 'right'; ctx.fillText('175+ bpm', 110, 21); ctx.textAlign = 'left';
    }
    function stop() { playing = false; playBtn.textContent = '\u25b6 Replay'; if (rafId) { cancelAnimationFrame(rafId); rafId = 0; } }
    function tick(ts) {
      if (!playing) return;
      if (!lastTs) lastTs = ts;
      const dt = Math.min(80, ts - lastTs); lastTs = ts;
      idx = Math.min(track.length - 1, idx + (dt / 10000) * speed * (track.length - 1));
      slider.value = String(Math.round(idx)); applyFollow(); draw();
      if (idx < track.length - 1) rafId = requestAnimationFrame(tick); else stop();
    }
    playBtn.addEventListener('click', () => {
      if (playing) { stop(); return; }
      if (idx >= track.length - 1.01) { idx = 0; slider.value = '0'; }
      playing = true; lastTs = 0; playBtn.textContent = '\u23f8 Pause'; applyFollow(); draw(); rafId = requestAnimationFrame(tick);
    });
    slider.addEventListener('input', () => { stop(); idx = parseInt(slider.value, 10); applyFollow(); draw(); });
    followBtn.addEventListener('click', () => {
      follow = !follow; followBtn.classList.toggle('active', follow); followBtn.setAttribute('aria-pressed', follow ? 'true' : 'false');
      if (follow && pz.getState().zoom <= 1.05) pz.setView(3.2, 0, 0);
      applyFollow(); draw();
    });
    const setSpeed = bindSpeed($('replay-speed'), s => { speed = s; });

    // Mile Splits SVG
    const sp = race.splits || [];
    if (sp.length >= 2) {
      const sw = 620, sh = 128, pl = 38, pr = 12, pt = 14, pb = 22, cw = sw - pl - pr, ch = sh - pt - pb;
      const paces = sp.map(x => x.pace_s), p0 = Math.min(...paces) - 20, p1 = Math.max(...paces) + 20;
      const bw = Math.max(4, (cw / sp.length) * 0.68);
      let svg = `<svg viewBox="0 0 ${sw} ${sh}" role="img" aria-label="Mile splits"><text x="${pl}" y="11" fill="#a3aec2" font-size="10.5" font-family="ui-monospace,monospace">MILE SPLITS (PACE &amp; HR)</text>`;
      sp.forEach((s, k) => {
        const x = pl + (k + 0.5) * (cw / sp.length) - bw * 0.5;
        const frac = (s.pace_s - p0) / Math.max(1, p1 - p0);
        const h = Math.max(6, frac * ch), y = pt + ch - h;
        svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${hrColor(s.hr)}" opacity="0.88"/>`;
        if (k === 0 || k === sp.length - 1 || (k + 1) % 5 === 0) {
          svg += `<text x="${(x + bw * 0.5).toFixed(1)}" y="${sh - 6}" text-anchor="middle" fill="#68738a" font-size="9.5" font-family="ui-monospace,monospace">${s.mi}</text>`;
        }
      });
      svg += `</svg>`;
      $('race-splits').innerHTML = svg;
    } else { $('race-splits').style.display = 'none'; }

    resize(); draw();
    window.addEventListener('resize', () => { resize(); applyFollow(); draw(); });
    window.__replayCtrl = {
      seekFrac: f => { stop(); idx = Math.max(0, Math.min(track.length - 1, f * (track.length - 1))); slider.value = String(Math.round(idx)); applyFollow(); draw(); },
      setFollow: on => { follow = !!on; followBtn.classList.toggle('active', follow); if (follow && pz.getState().zoom <= 1.05) pz.setView(3.2, 0, 0); applyFollow(); draw(); },
      setSpeed: s => setSpeed(s),
      getState: () => ({ idx, maxIdx: track.length - 1, follow, ...pz.getState() })
    };
  })();

  // 8. AURA BODY TIE-IN
  (function initBody() {
    const b = U.body;
    if (!b || !b.months || !b.months.length) { hideSec('body'); return; }
    const rTxt = b.hrv_run_r != null ? `Monthly HRV vs running volume correlation r = ${b.hrv_run_r}.` : `Monthly running volume alongside overnight recovery across ${b.months.length} months.`;
    $('body-dek').textContent = rTxt;

    const W = 680, H = 205, pl = 38, pr = 38, pt = 22, pb = 26, cw = W - pl - pr, ch = H - pt - pb, n = b.months.length;
    const hrvVals = b.hrv.filter(v => v != null), hasHrv = hrvVals.length >= 2;
    const hMin = hasHrv ? Math.floor(Math.min(...hrvVals) - 5) : 35, hMax = hasHrv ? Math.ceil(Math.max(...hrvVals) + 5) : 80;
    const rMax = Math.max(30, ...b.run_mi);
    const xOf = i => pl + (n === 1 ? cw * 0.5 : (i / (n - 1)) * cw);
    const yH = v => pt + ch - ((v - hMin) / Math.max(1, hMax - hMin)) * ch;
    const yR = v => pt + ch - (v / rMax) * ch;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Monthly HRV and running miles">`;
    [0, 0.5, 1].forEach(f => {
      const y = pt + ch * (1 - f);
      svg += `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${W - pr}" y2="${y.toFixed(1)}" stroke="rgba(255,255,255,0.06)"/>`;
      if (hasHrv) svg += `<text x="${pl - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#3ddc97" font-size="10" font-family="ui-monospace,monospace">${Math.round(hMin + f*(hMax - hMin))}</text>`;
      svg += `<text x="${W - pr + 5}" y="${(y + 3).toFixed(1)}" fill="#fc4c02" font-size="10" font-family="ui-monospace,monospace">${Math.round(f * rMax)}</text>`;
    });
    const bw = Math.max(6, (cw / Math.max(1, n)) * 0.45);
    b.run_mi.forEach((mi, i) => {
      const y = yR(mi);
      svg += `<rect x="${(xOf(i) - bw*0.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${(pt + ch - y).toFixed(1)}" rx="2" fill="#fc4c02" fill-opacity="0.38"/>`;
    });
    if (hasHrv) {
      const pts = b.hrv.map((v, i) => v == null ? null : [xOf(i), yH(v)]).filter(Boolean);
      const d = pts.map((p, k) => `${k === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
      svg += `<path d="${d}" fill="none" stroke="#3ddc97" stroke-width="2.5"/>`;
      pts.forEach(p => { svg += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.2" fill="#3ddc97"/>`; });
    }
    const step = Math.max(1, Math.ceil(n / 7));
    b.months.forEach((m, i) => {
      if (i % step === 0 || i === n - 1) svg += `<text x="${xOf(i).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#68738a" font-size="10" font-family="ui-monospace,monospace">${esc(m.slice(2))}</text>`;
    });
    svg += `<text x="${pl}" y="13" fill="#3ddc97" font-size="10" font-family="ui-monospace,monospace">${hasHrv ? 'HRV (ms)' : ''}</text><text x="${W - pr}" y="13" text-anchor="end" fill="#fc4c02" font-size="10" font-family="ui-monospace,monospace">Run mi</text></svg>`;
    $('body-chart').innerHTML = svg;

    const nn = b.next_night || {}, cards = [];
    if (nn.long || nn.short || nn.rest) {
      const cell = (lbl, obj, col) => obj ? `<div class="nn-cell"><div class="nn-v" style="color:${col}">${obj.hrv != null ? obj.hrv + ' ms' : (obj.asleep_h != null ? obj.asleep_h + ' h' : '--')}</div><div class="nn-l">${lbl} (n=${obj.n})</div></div>` : '';
      cards.push(`<div class="u-card"><div class="mf-k">Next-night recovery by run load</div><div class="nn-row">${cell('Long (8+ mi)', nn.long, '#fb7185')}${cell('Easy run', nn.short, '#3ddc97')}${cell('Rest day', nn.rest, '#a3aec2')}</div></div>`);
    }
    const lastM = b.months[n - 1], lastRun = b.run_mi[n - 1], lastHrv = b.hrv[n - 1], lastSlp = b.sleep_h[n - 1];
    cards.push(`<div class="u-card"><div class="mf-k">Latest month (${esc(lastM)})</div><div class="era-stats u-num" style="margin-top:10px;font-size:14px"><span>${lastRun} run mi</span>${lastHrv != null ? `<span>${lastHrv} ms HRV</span>` : ''}${lastSlp != null ? `<span>${lastSlp} h sleep</span>` : ''}</div></div>`);
    $('body-cards').innerHTML = cards.join('');
  })();

  window.__ready = true;
})();
"""
