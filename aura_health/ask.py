"""Ask Aura Q&A orchestrator (deterministic fact pack + strictly grounded LLM answer)."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .config import AuraConfig
from .credentials import CredentialStore
from .factpack import CRUNCH_METRIC_LABELS, build_fact_pack, normalize_crunch_metrics
from .llm import complete

SYSTEM_PROMPT = """You are Aura, a personal health insight assistant.
Answer ONLY using numbers and facts present in the provided Fact Pack.
Rules:
1. If the Fact Pack does not contain the data needed to answer, say "That is not in your data."
2. Write in warm, direct, plain English (like a sharp friend who knows their numbers).
3. Lead with the answer in the first sentence, then use 2 to 4 concise bullets. Keep total length under ~180 words.
4. Round numbers sensibly (e.g., HRV to whole ms, sleep hours to 1 decimal, miles to 1 decimal).
5. NEVER output internal or snake_case column names (say "Body Battery at wake", not "day_bb_wake").
6. NEVER invent dates or metrics, and NEVER give a medical diagnosis (you may suggest checking with a doctor if numbers look unusually off)."""

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_answer(text: str, max_chars: int = 3000) -> str:
    cleaned = _ANSI_RE.sub("", text or "")
    cleaned = _CTRL_RE.sub("", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def ask_aura(
    cfg: AuraConfig,
    creds: CredentialStore,
    df: pd.DataFrame,
    activities: list[dict[str, Any]] | None = None,
    findings: list[dict[str, Any]] | None = None,
    question: str = "",
    mode: str = "ask",
    date_from: str | None = None,
    date_to: str | None = None,
    preset: str | None = None,
    metrics: list[str] | tuple[str, ...] | None = None,
    fact_pack_only: bool = False,
) -> dict[str, Any]:
    mode = (mode or "ask").strip().lower()
    if mode not in ("ask", "recent", "range", "crunch"):
        raise ValueError("mode must be one of: ask, recent, range, crunch")
    q_clean = (question or "").strip()
    if len(q_clean) > 500:
        raise ValueError("Question must be 500 characters or fewer.")
    if mode == "ask" and not q_clean:
        raise ValueError("Please enter a question.")

    selected_metrics: list[str] | None = None
    if mode == "crunch":
        selected_metrics = normalize_crunch_metrics(metrics)

    pack = build_fact_pack(
        df=df,
        activities=activities,
        findings=findings,
        mode=mode,
        question=q_clean,
        date_from=date_from,
        date_to=date_to,
        preset=preset,
        metrics=selected_metrics,
    )
    if fact_pack_only:
        return {"answer": "", "pack": pack}

    if mode == "recent":
        prompt_q = q_clean or "Analyze my most recent night, recent activity, and current recovery vs my normal baseline."
    elif mode == "range":
        prompt_q = q_clean or f"Summarize my sleep, recovery, and activity between {pack['window_start']} and {pack['window_end']} vs my baseline."
    elif mode == "crunch":
        m_labels = ", ".join(CRUNCH_METRIC_LABELS[m] for m in (selected_metrics or []))
        base_q = f"Crunch my {m_labels} data from {pack['window_start']} to {pack['window_end']} vs my baseline."
        prompt_q = f"{base_q} Focus on: {q_clean}" if q_clean else base_q
    else:
        prompt_q = q_clean

    user_prompt = f"User question: {prompt_q}\n\n---\n{pack['markdown']}"
    api_key = creds.get(f"llm_{cfg.llm.provider}_key")
    raw = complete(cfg.llm, api_key, SYSTEM_PROMPT, user_prompt, max_tokens=600)
    out: dict[str, Any] = {
        "answer": sanitize_answer(raw),
        "window_start": pack["window_start"],
        "window_end": pack["window_end"],
        "n_rows": pack["n_rows"],
        "mode": mode,
        "pack_bytes": len(pack["markdown"].encode("utf-8")),
    }
    if mode == "crunch":
        out["preset"] = pack.get("preset", preset or "7d")
        out["metrics"] = pack.get("metrics", selected_metrics or [])
    return out
