"""Localhost-only HTTP server combining the HTML report and interactive Ask Aura UI."""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pandas as pd

from . import __version__
from .ask import ask_aura
from .config import AuraConfig
from .credentials import CredentialStore, redact_secrets
from .findings import Finding, SkippedModule
from .llm import LLMError
from .report import findings_to_json, render_report_html

ASK_PANEL_HTML = """
<section id="ask-aura" class="sec">
  <div class="card">
    <div class="eyebrow">Ask Aura</div>
    <h3 style="margin-top:4px">Ask your health data</h3>
    <p class="sec-note">Answers are generated strictly from a compact summary of your local numbers.</p>
    <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap">
      <input id="aura-q" type="text" maxlength="500" placeholder="e.g. How did I recover after long runs?"
        style="flex:1 1 220px;padding:9px 11px;border-radius:10px;border:1px solid var(--line-strong);background:var(--surface-2);color:var(--ink);font:inherit">
      <button id="aura-ask-btn" type="button"
        style="padding:9px 15px;border-radius:10px;border:none;background:var(--accent);color:#fff;font-weight:650;cursor:pointer">Ask</button>
      <button id="aura-recent-btn" type="button"
        style="padding:9px 12px;border-radius:10px;border:1px solid var(--line-strong);background:var(--surface-2);color:var(--ink);font-weight:600;cursor:pointer">Analyze most recent</button>
    </div>
    <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;align-items:center">
      <label class="sec-note">From <input id="aura-from" type="date" style="padding:5px 8px;border-radius:8px;border:1px solid var(--line-strong);background:var(--surface-2);color:var(--ink)"></label>
      <label class="sec-note">To <input id="aura-to" type="date" style="padding:5px 8px;border-radius:8px;border:1px solid var(--line-strong);background:var(--surface-2);color:var(--ink)"></label>
      <button id="aura-range-btn" type="button"
        style="padding:7px 12px;border-radius:10px;border:1px solid var(--line-strong);background:var(--surface-2);color:var(--ink);font-weight:600;cursor:pointer">Crunch range</button>
    </div>
    <div id="aura-status" class="sec-note" style="margin-top:8px"></div>
    <div id="aura-answer" style="margin-top:10px"></div>
    <div id="aura-history" style="margin-top:10px"></div>
  </div>
</section>
<script>
(function(){
  const qEl = document.getElementById('aura-q');
  const fromEl = document.getElementById('aura-from');
  const toEl = document.getElementById('aura-to');
  const statusEl = document.getElementById('aura-status');
  const ansEl = document.getElementById('aura-answer');
  const histEl = document.getElementById('aura-history');

  function appendFormattedText(parent, text) {
    const parts = text.split(/(\\*\\*[^*]+\\*\\*)/g);
    for (const part of parts) {
      if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
        const strong = document.createElement('strong');
        strong.textContent = part.slice(2, -2);
        parent.appendChild(strong);
      } else {
        parent.appendChild(document.createTextNode(part));
      }
    }
  }

  function renderSafeAnswer(container, text, meta) {
    while (container.firstChild) container.removeChild(container.firstChild);
    const box = document.createElement('div');
    box.style.padding = '11px 13px';
    box.style.borderRadius = '12px';
    box.style.background = 'var(--surface-2)';
    const lines = String(text || '').split(/\\r?\\n/);
    let ul = null;
    for (const raw of lines) {
      const line = raw.trim();
      if (!line) { ul = null; continue; }
      if (line.startsWith('- ') || line.startsWith('* ')) {
        if (!ul) { ul = document.createElement('ul'); ul.className = 'clean-list'; box.appendChild(ul); }
        const li = document.createElement('li');
        appendFormattedText(li, line.slice(2));
        ul.appendChild(li);
      } else {
        ul = null;
        const p = document.createElement('p');
        appendFormattedText(p, line);
        box.appendChild(p);
      }
    }
    if (meta) {
      const foot = document.createElement('div');
      foot.className = 'sec-note';
      foot.style.marginTop = '6px';
      foot.textContent = meta;
      box.appendChild(foot);
    }
    container.appendChild(box);
  }

  async function runAsk(payload) {
    const t0 = Date.now();
    statusEl.textContent = 'Thinking...';
    const timer = setInterval(() => {
      statusEl.textContent = 'Thinking... (' + Math.round((Date.now() - t0) / 1000) + 's)';
    }, 500);
    try {
      const resp = await fetch('/api/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        statusEl.textContent = data.error || ('Request failed (' + resp.status + ')');
        return;
      }
      statusEl.textContent = 'Done in ' + data.elapsed_s + 's';
      renderSafeAnswer(ansEl, data.answer, 'Window: ' + data.window_start + ' to ' + data.window_end + ' (' + data.n_rows + ' days)');
      const item = document.createElement('details');
      item.style.marginTop = '6px';
      const sum = document.createElement('summary');
      sum.className = 'sec-note';
      sum.style.cursor = 'pointer';
      sum.textContent = (payload.question || payload.mode) + ' (' + data.window_start + '..' + data.window_end + ')';
      item.appendChild(sum);
      const inner = document.createElement('div');
      inner.style.marginTop = '4px';
      renderSafeAnswer(inner, data.answer, '');
      item.appendChild(inner);
      histEl.prepend(item);
    } catch (err) {
      statusEl.textContent = 'Network error: ' + err.message;
    } finally {
      clearInterval(timer);
    }
  }

  document.getElementById('aura-ask-btn').addEventListener('click', () => {
    runAsk({mode: 'ask', question: qEl.value});
  });
  document.getElementById('aura-recent-btn').addEventListener('click', () => {
    runAsk({mode: 'recent', question: ''});
  });
  document.getElementById('aura-range-btn').addEventListener('click', () => {
    runAsk({mode: 'range', from: fromEl.value, to: toEl.value, question: qEl.value});
  });
})();
</script>
"""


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
    """Create a localhost-only ThreadingHTTPServer serving the report + /api/ask."""
    findings_json = findings_to_json(findings)
    page_html = render_report_html(
        df=df,
        findings=findings,
        ctx=ctx,
        skipped=skipped,
        sources_used=sources_used,
        extra_section_html=ASK_PANEL_HTML,
        extra_nav_pill='<a class="nav-pill" href="#ask-aura">Ask</a>',
        activities=activities,
        privacy_cfg=cfg.privacy,
    ).encode("utf-8")

    class AuraHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_html)))
                self.end_headers()
                self.wfile.write(page_html)
                return
            if self.path == "/api/health":
                self._send_json(200, {
                    "ok": True,
                    "version": __version__,
                    "llm_provider": cfg.llm.provider,
                    "sources": sources_used or cfg.sources.enabled,
                    "data_rows": int(len(df)),
                })
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/ask":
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

            t0 = time.monotonic()
            try:
                res = ask_aura(
                    cfg=cfg,
                    creds=creds,
                    df=df,
                    activities=activities,
                    findings=findings_json,
                    question=str(body.get("question") or ""),
                    mode=str(body.get("mode") or "ask"),
                    date_from=body.get("from"),
                    date_to=body.get("to"),
                )
                elapsed = round(time.monotonic() - t0, 2)
                self._send_json(200, {"ok": True, "elapsed_s": elapsed, **res})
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
