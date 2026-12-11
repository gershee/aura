"""Provider-agnostic minimal HTTP client for Anthropic, Gemini, and OpenAI-compatible APIs."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .config import DEFAULT_BASE_URLS, DEFAULT_LLM_MODELS, LLMConfig
from .credentials import redact_secrets


class LLMError(RuntimeError):
    """Raised when an LLM request fails or no provider is configured."""


def _urlopen(req: urllib.request.Request, timeout: float):
    host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 45.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with _urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise LLMError(redact_secrets(f"LLM HTTP {exc.code}: {err_body or exc.reason}")) from exc
    except urllib.error.URLError as exc:
        raise LLMError(redact_secrets(f"LLM connection failed: {exc.reason}")) from exc
    except Exception as exc:
        raise LLMError(redact_secrets(f"LLM request error: {exc}")) from exc


def complete(
    cfg: LLMConfig,
    api_key: str | None,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 600,
    timeout: float = 45.0,
) -> str:
    """Send a chat completion request using stdlib urllib only."""
    provider = (cfg.provider or "none").strip().lower()
    if provider == "none":
        raise LLMError("No LLM provider configured. Run 'aura setup' to configure Anthropic, Gemini, or OpenAI-compatible.")

    model = cfg.model or DEFAULT_LLM_MODELS.get(provider, "")
    base = (cfg.base_url or DEFAULT_BASE_URLS.get(provider, "")).rstrip("/")

    if provider == "anthropic":
        if not api_key:
            raise LLMError("Missing Anthropic API key. Run 'aura setup' to store it.")
        url = f"{base}/v1/messages"
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = _post_json(
            url,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            payload=payload,
            timeout=timeout,
        )
        blocks = data.get("content") or []
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        text = "\n".join(t for t in texts if t).strip()
        if not text:
            raise LLMError("Anthropic returned an empty response.")
        return text

    if provider == "gemini":
        if not api_key:
            raise LLMError("Missing Google Gemini API key. Run 'aura setup' to store it.")
        url = f"{base}/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.2},
        }
        data = _post_json(
            url,
            headers={"x-goog-api-key": api_key},
            payload=payload,
            timeout=timeout,
        )
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError("Gemini returned no candidates.")
        parts = ((cands[0].get("content") or {}).get("parts") or [])
        text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise LLMError("Gemini returned an empty response.")
        return text

    if provider == "openai":
        url = f"{base}/chat/completions"
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _post_json(url, headers=headers, payload=payload, timeout=timeout)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("OpenAI-compatible endpoint returned no choices.")
        msg = choices[0].get("message") or {}
        text = str(msg.get("content") or "").strip()
        if not text:
            raise LLMError("OpenAI-compatible endpoint returned an empty response.")
        return text

    raise LLMError(f"Unsupported LLM provider: {provider!r}")


def verify_connection(cfg: LLMConfig, api_key: str | None, timeout: float = 15.0) -> tuple[bool, str]:
    """Run one tiny test call to verify credentials and endpoint reachability."""
    if (cfg.provider or "none").lower() == "none":
        return True, "Skipped (report-only mode)."
    try:
        reply = complete(cfg, api_key, "Reply briefly.", "Reply with OK.", max_tokens=12, timeout=timeout)
        return True, f"Connected ({reply[:40].strip()})"
    except Exception as exc:
        return False, redact_secrets(str(exc))
