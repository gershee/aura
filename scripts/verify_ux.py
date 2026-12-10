"""Automated headless-Chrome visual and DOM verification for Aura v3 HTML reports.

Uses Chrome ``--remote-debugging-pipe`` (stdlib only, zero network/ports).
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_SHOTS = Path("/tmp/aura-ux-shots")

CODE_TOKENS = [
    "hr_ok",
    "illness_like",
    "bed_h18",
    "day_stress_avg",
    "run_miles",
    "ef_pct",
    "->",
    ">=",
    "<=",
    "AUC =",
    "/Users/",
    "live Garmin pull",
    "aftermath",
    "p10\u2013p90",
    "p10-p90",
]


def _default_html_path() -> Path | None:
    """Locate the latest Aura-v3-*.html in the demo or configured out directory."""
    try:
        from aura import config

        candidates_dirs = [config.demo_home() / "out", config.OUT]
    except Exception:  # noqa: BLE001
        candidates_dirs = [Path.home() / ".aura-demo" / "out", Path("/tmp/aura-jobc-demo/out")]

    for d in candidates_dirs:
        if d.is_dir():
            files = sorted(d.glob("Aura-v3-*.html"))
            if files:
                return files[-1]
    return None


class PipeCDP:
    def __init__(self, url: str) -> None:
        self.url = url
        self.next_id = 1
        self.user_data = Path(f"/tmp/chrome-ux-verify-{os.getpid()}")
        shutil.rmtree(self.user_data, ignore_errors=True)
        self.user_data.mkdir(parents=True, exist_ok=True)
        c2p_r, c2p_w = os.pipe()
        p2c_r, p2c_w = os.pipe()
        c_in = fcntl.fcntl(p2c_r, fcntl.F_DUPFD, 10)
        c_out = fcntl.fcntl(c2p_w, fcntl.F_DUPFD, 10)
        os.close(p2c_r)
        os.close(c2p_w)
        os.set_inheritable(c_in, True)
        os.set_inheritable(c_out, True)

        def _preexec() -> None:
            os.dup2(c_in, 3)
            os.dup2(c_out, 4)
            if c_in not in (3, 4):
                os.close(c_in)
            if c_out not in (3, 4):
                os.close(c_out)

        self.proc = subprocess.Popen(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-background-networking",
                f"--user-data-dir={self.user_data}",
                "--remote-debugging-pipe",
                "about:blank",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(3, 4, c_in, c_out),
            preexec_fn=_preexec,
        )
        os.close(c_in)
        os.close(c_out)
        self.wfd = p2c_w
        self.rfd = c2p_r
        self.buf = b""
        self.session_id: str | None = None

    def _send(self, method: str, params: dict | None = None, session_id: str | None = None) -> int:
        mid = self.next_id
        self.next_id += 1
        msg: dict = {"id": mid, "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        raw = json.dumps(msg).encode("utf-8") + b"\0"
        os.write(self.wfd, raw)
        return mid

    def _recv_until(self, target_id: int, timeout: float = 20.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            while b"\0" in self.buf:
                frame, self.buf = self.buf.split(b"\0", 1)
                if not frame:
                    continue
                obj = json.loads(frame.decode("utf-8"))
                if obj.get("id") == target_id:
                    if "error" in obj:
                        raise RuntimeError(f"CDP error: {obj['error']}")
                    return obj.get("result", {})
            chunk = os.read(self.rfd, 65536)
            if not chunk:
                raise RuntimeError("Chrome CDP pipe closed unexpectedly")
            self.buf += chunk
        raise TimeoutError(f"CDP timeout waiting for id={target_id}")

    def call(self, method: str, params: dict | None = None, target: bool = True) -> dict:
        sid = self.session_id if target else None
        mid = self._send(method, params, session_id=sid)
        return self._recv_until(mid)

    def start(self) -> None:
        targets = self.call("Target.getTargets", target=False).get("targetInfos", [])
        page_id = next((t["targetId"] for t in targets if t["type"] == "page"), None)
        if not page_id:
            page_id = self.call("Target.createTarget", {"url": "about:blank"}, target=False)["targetId"]
        res = self.call("Target.attachToTarget", {"targetId": page_id, "flatten": True}, target=False)
        self.session_id = res["sessionId"]
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 414, "height": 900, "deviceScaleFactor": 2, "mobile": True},
        )
        self.call("Page.navigate", {"url": self.url})
        for _ in range(50):
            if self.eval("document.readyState") == "complete":
                break
            time.sleep(0.1)
        time.sleep(0.25)

    def eval(self, expr: str):
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS error: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def screenshot(self, path: Path, clip: dict | None = None, capture_beyond: bool = True) -> None:
        params: dict = {"format": "png", "captureBeyondViewport": capture_beyond}
        if clip:
            params["clip"] = clip
        data = self.call("Page.captureScreenshot", params)["data"]
        path.write_bytes(base64.b64decode(data))

    def close(self) -> None:
        for fd in (self.wfd, self.rfd):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.user_data, ignore_errors=True)


AUDIT_JS = """
(() => {
  document.querySelectorAll('details').forEach(d => d.removeAttribute('open'));

  const innerW = window.innerWidth;
  const scrollW = document.documentElement.scrollWidth;
  const scrollH = document.documentElement.scrollHeight;

  function isHidden(el) {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName.toLowerCase();
    if (tag === 'script' || tag === 'style' || tag === 'noscript' || tag === 'title') return true;
    const st = getComputedStyle(el);
    return st.display === 'none' || st.visibility === 'hidden';
  }

  function insideClosedDetails(el) {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const parent = cur.parentElement;
      if (parent && parent.tagName && parent.tagName.toLowerCase() === 'details' && !parent.hasAttribute('open')) {
        if (cur.tagName.toLowerCase() !== 'summary') return true;
      }
      cur = parent;
    }
    return false;
  }

  const textParts = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const p = node.parentElement;
    if (!p) continue;
    if (p.closest('svg, script, style, title')) continue;
    if (insideClosedDetails(p)) continue;
    let hidden = false;
    let anc = p;
    while (anc && anc !== document.body) {
      if (isHidden(anc)) { hidden = true; break; }
      anc = anc.parentElement;
    }
    if (hidden) continue;
    const t = node.nodeValue.replace(/\\s+/g, ' ').trim();
    if (t) textParts.push(t);
  }
  const visibleText = textParts.join(' ');
  const words = visibleText ? visibleText.split(/\\s+/).filter(Boolean).length : 0;

  const tokens = %TOKENS%;
  const tokenHits = [];
  for (const tok of tokens) {
    const idx = visibleText.indexOf(tok);
    if (idx !== -1) {
      const snippet = visibleText.slice(Math.max(0, idx - 25), Math.min(visibleText.length, idx + tok.length + 25));
      tokenHits.push({ token: tok, snippet });
    }
  }
  const snakeMatches = visibleText.match(/\\b[a-z][a-z0-9]*_[a-z0-9_]+\\b/g) || [];
  for (const sm of snakeMatches.slice(0, 6)) {
    const idx = visibleText.indexOf(sm);
    tokenHits.push({
      token: 'snake_case:' + sm,
      snippet: visibleText.slice(Math.max(0, idx - 20), Math.min(visibleText.length, idx + sm.length + 20)),
    });
  }
  const pathMatches = visibleText.match(/\\/(?:Users|home|tmp|var)\\/\\S+/g) || [];
  for (const pm of pathMatches.slice(0, 4)) {
    tokenHits.push({ token: 'path:' + pm, snippet: pm });
  }

  const overflows = [];
  document.querySelectorAll('section, .card, table, svg, nav, .nav-pill').forEach(el => {
    if (insideClosedDetails(el) || isHidden(el)) return;
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return;
    if (el.classList.contains('nav-pill') && el.closest('.nav-scroll')) return;
    if (r.right > innerW + 1.5) {
      overflows.push({
        tag: el.tagName.toLowerCase(),
        cls: (el.className && typeof el.className === 'string') ? el.className : '',
        right: Math.round(r.right * 10) / 10,
        innerW
      });
    }
  });

  let minSvgPx = 999;
  const smallSvgTexts = [];
  document.querySelectorAll('svg').forEach((svg, si) => {
    if (insideClosedDetails(svg) || isHidden(svg)) return;
    const r = svg.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const vb = svg.viewBox && svg.viewBox.baseVal && svg.viewBox.baseVal.width ? svg.viewBox.baseVal.width : r.width;
    const scale = r.width / vb;
    svg.querySelectorAll('text').forEach(t => {
      const txt = (t.textContent || '').trim();
      if (!txt) return;
      const fsAttr = parseFloat(t.getAttribute('font-size') || getComputedStyle(t).fontSize || '12');
      const renderedPx = Math.round(fsAttr * scale * 10) / 10;
      if (renderedPx < minSvgPx) minSvgPx = renderedPx;
      if (renderedPx < 11.0) {
        smallSvgTexts.push({ svgIndex: si, label: svg.getAttribute('aria-label') || '', text: txt.slice(0, 24), renderedPx });
      }
    });
  });

  const sections = [];
  document.querySelectorAll('main > section').forEach(sec => {
    const r = sec.getBoundingClientRect();
    sections.push({
      id: sec.id || '',
      top: Math.round(r.top + window.scrollY),
      height: Math.round(r.height),
    });
  });

  const insightCards = [];
  document.querySelectorAll('#insights .insight-card').forEach((card, idx) => {
    const r = card.getBoundingClientRect();
    insightCards.push({
      index: idx + 1,
      top: Math.round(r.top + window.scrollY),
      height: Math.round(r.height),
    });
  });

  return {
    innerW,
    scrollW,
    overflow: scrollW > innerW + 1,
    scrollH,
    words,
    tokenHits,
    overflows: overflows.slice(0, 12),
    minSvgPx: minSvgPx === 999 ? null : minSvgPx,
    smallSvgTexts: smallSvgTexts.slice(0, 15),
    sections,
    insightCards,
  };
})()
""".replace("%TOKENS%", json.dumps(CODE_TOKENS))


def run_audit(
    html_path: Path,
    shots_dir: Path,
    metrics_only: bool = False,
    strict: bool = False,
    max_height: int = 6000,
) -> int:
    if not html_path.is_file():
        print(f"ERROR: HTML file not found: {html_path}", file=sys.stderr)
        return 2
    if not Path(CHROME).is_file():
        print(f"ERROR: Chrome not found at {CHROME}", file=sys.stderr)
        return 2

    cdp = PipeCDP(html_path.resolve().as_uri())
    try:
        cdp.start()
        cdp.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "light"}]})
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 414, "height": 900, "deviceScaleFactor": 2, "mobile": True},
        )
        time.sleep(0.15)
        m414 = cdp.eval(AUDIT_JS)

        if not metrics_only:
            shots_dir.mkdir(parents=True, exist_ok=True)
            full_h = min(int(m414["scrollH"]), 16000)
            cdp.screenshot(
                shots_dir / "mobile-full.png",
                clip={"x": 0, "y": 0, "width": 414, "height": full_h, "scale": 1},
            )

            secs = {s["id"]: s for s in m414["sections"]}
            shot_targets = [("mobile-today.png", 0)]
            if "week" in secs:
                shot_targets.append(("mobile-week.png", max(0, secs["week"]["top"] - 64)))
            if "insights" in secs:
                shot_targets.append(("mobile-insights.png", max(0, secs["insights"]["top"] - 64)))
            if "details" in secs:
                shot_targets.append(("mobile-details.png", max(0, secs["details"]["top"] - 64)))

            for name, y in shot_targets:
                ch = min(900, max(200, int(m414["scrollH"]) - y))
                cdp.screenshot(
                    shots_dir / name,
                    clip={"x": 0, "y": y, "width": 414, "height": ch, "scale": 1},
                )

            cdp.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "dark"}]})
            time.sleep(0.15)
            cdp.screenshot(
                shots_dir / "mobile-dark-today.png",
                clip={"x": 0, "y": 0, "width": 414, "height": 900, "scale": 1},
            )
            cdp.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "light"}]})

        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1280, "height": 900, "deviceScaleFactor": 2, "mobile": False},
        )
        time.sleep(0.2)
        m1280 = cdp.eval(AUDIT_JS)

        if not metrics_only:
            full_dh = min(int(m1280["scrollH"]), 16000)
            cdp.screenshot(
                shots_dir / "desktop-full.png",
                clip={"x": 0, "y": 0, "width": 1280, "height": full_dh, "scale": 1},
            )
            cdp.screenshot(
                shots_dir / "desktop-top.png",
                clip={"x": 0, "y": 0, "width": 1280, "height": 900, "scale": 1},
            )
            dsecs = {s["id"]: s for s in m1280["sections"]}
            if "insights" in dsecs:
                y_din = max(0, dsecs["insights"]["top"] - 64)
                cdp.screenshot(
                    shots_dir / "desktop-insights.png",
                    clip={"x": 0, "y": y_din, "width": 1280, "height": min(900, int(m1280["scrollH"]) - y_din), "scale": 1},
                )

        summary = {
            "file": str(html_path),
            "mobile_414": {
                "innerWidth": m414["innerW"],
                "scrollWidth": m414["scrollW"],
                "overflow": m414["overflow"],
                "scrollHeight": m414["scrollH"],
                "visible_words": m414["words"],
                "min_svg_font_px": m414["minSvgPx"],
                "small_svg_texts_lt_11px": m414["smallSvgTexts"],
                "code_token_hits": m414["tokenHits"],
                "element_overflows": m414["overflows"],
                "insight_cards": len(m414.get("insightCards") or []),
                "sections": m414["sections"],
            },
            "desktop_1280": {
                "innerWidth": m1280["innerW"],
                "scrollWidth": m1280["scrollW"],
                "overflow": m1280["overflow"],
                "scrollHeight": m1280["scrollH"],
                "visible_words": m1280["words"],
                "min_svg_font_px": m1280["minSvgPx"],
                "small_svg_texts_lt_11px": m1280["smallSvgTexts"],
                "code_token_hits": m1280["tokenHits"],
                "element_overflows": m1280["overflows"],
            },
        }
        print(json.dumps(summary, indent=2))

        if strict:
            failures = []
            if m414["overflow"]:
                failures.append(f"414 horizontal overflow: {m414['scrollW']} > {m414['innerW']}")
            if m1280["overflow"]:
                failures.append(f"1280 horizontal overflow: {m1280['scrollW']} > {m1280['innerW']}")
            if m414["scrollH"] >= max_height:
                failures.append(f"414 height {m414['scrollH']} >= {max_height}")
            if m414["tokenHits"] or m1280["tokenHits"]:
                hits = (m414["tokenHits"] or []) + (m1280["tokenHits"] or [])
                failures.append(f"Code tokens in visible text: {[h['token'] for h in hits[:8]]}")
            if m414["smallSvgTexts"]:
                failures.append(f"SVG texts < 11px at 414: {m414['smallSvgTexts'][:5]}")
            if failures:
                print("FAIL:", "; ".join(failures), file=sys.stderr)
                return 1
        return 0
    finally:
        cdp.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Aura v3 HTML layout and capture UX screenshots.")
    ap.add_argument("html", nargs="?", default=None, help="Path to Aura-v3-*.html (defaults to latest demo out HTML)")
    ap.add_argument("--shots-dir", default=str(DEFAULT_SHOTS), help="Directory for PNG screenshots (outside repo)")
    ap.add_argument("--metrics-only", action="store_true", help="Run DOM checks without saving screenshots")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any UX gate fails")
    ap.add_argument("--max-height", type=int, default=6000, help="Strict mobile 414px scrollHeight ceiling")
    args = ap.parse_args()

    target = Path(args.html) if args.html else _default_html_path()
    if target is None:
        print("ERROR: No Aura-v3-*.html found; pass HTML path explicitly or run `aura run --demo`.", file=sys.stderr)
        return 2

    return run_audit(
        target,
        Path(args.shots_dir),
        metrics_only=args.metrics_only,
        strict=args.strict,
        max_height=args.max_height,
    )


if __name__ == "__main__":
    raise SystemExit(main())
