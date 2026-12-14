"""SubQ Savant 1-Shot Forensic Contradiction & Multi-Company Contagion Engine + Cached Follow-up Q&A."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from .config import (
    PRICE_CACHED_INPUT_PER_1M,
    PRICE_INPUT_PER_1M,
    PRICE_OUTPUT_PER_1M,
    SONNET_INPUT_PER_1M,
    SUBQ_API_KEY,
    SUBQ_BASE_URL,
    SUBQ_MODEL,
)

FORENSIC_SYSTEM_PROMPT = """You are an elite forensic financial & legal analyst conducting a 1-shot, full-corpus multi-year SEC EDGAR audit.
You have been given MULTIPLE YEARS of complete SEC 10-K and 10-Q filings in ONE single context window (no chunking, no RAG).

Your mission: uncover the most important CROSS-YEAR findings that a short-context RAG system would miss because the evidence is spread across different years, distant sections, or subtle wording shifts.

CRITICAL RULES:
1. Every finding MUST connect evidence from AT LEAST 2 DIFFERENT YEARS/FILINGS.
2. Every `quote` MUST be an EXACT, VERBATIM substring copied character-for-character from the filing text (20 to 45 words). Do NOT paraphrase, do NOT invent text, do NOT use ellipsis. Our automated verifier checks every quote against the raw SEC text on disk.
3. Use the exact `DOC_ID` shown in each `DOCUMENT_START | DOC_ID: ...` header.
4. Output ONLY valid JSON matching the exact schema below—no markdown fences, no commentary outside JSON.

JSON SCHEMA:
{
  "executive_summary": "3-4 crisp sentences summarizing the company's decade-long strategic, risk, and disclosure evolution uncovered across the full corpus.",
  "findings": [
    {
      "id": "F01",
      "category": "CONTRADICTION | SILENT_RISK_SHIFT | TIMELINE_SLIP | HIDDEN_EXPOSURE",
      "severity": "CRITICAL | HIGH | MEDIUM",
      "title": "Punchy, specific forensic headline (max 12 words)",
      "summary": "2-3 concrete sentences explaining the cross-year shift, contradiction, or hidden exposure.",
      "why_rag_misses_this": "1-2 sentences explaining why top-K chunk retrieval fails to connect these distant filings/sections.",
      "timeline_span": "e.g. 2017 -> 2025",
      "topic": "Short 2-3 word theme label (e.g. Autonomy & FSD, China & Tariffs, Key-Man Risk)",
      "tickers_involved": ["TICKER"],
      "evidence": [
        {
          "doc_id": "EXACT_DOC_ID_FROM_HEADER",
          "ticker": "TICKER",
          "year": 2018,
          "section": "Item 1A. Risk Factors (or Item 7. MD&A, Note X, etc.)",
          "quote": "Exact verbatim quote copied directly from the filing text.",
          "interpretation": "One concise sentence on what this quote establishes."
        },
        {
          "doc_id": "EXACT_DOC_ID_FROM_HEADER",
          "ticker": "TICKER",
          "year": 2025,
          "section": "Item 1A. Risk Factors",
          "quote": "Exact verbatim quote from the later filing showing the contradiction or shift.",
          "interpretation": "One concise sentence on how this contradicts or alters the earlier stance."
        }
      ]
    }
  ],
  "evolution_tracks": [
    {
      "theme": "Theme name (e.g. Autonomous Driving & Liability)",
      "trajectory": "One-sentence arc of how disclosures evolved from earliest to latest filing.",
      "milestones": [
        {"year": 2017, "doc_id": "EXACT_DOC_ID", "stance": "Short 6-10 word summary of stance that year"},
        {"year": 2021, "doc_id": "EXACT_DOC_ID", "stance": "Short 6-10 word summary"},
        {"year": 2025, "doc_id": "EXACT_DOC_ID", "stance": "Short 6-10 word summary"}
      ]
    }
  ]
}

Produce 10 to 12 diverse, high-impact findings covering all 4 categories (CONTRADICTION, SILENT_RISK_SHIFT, TIMELINE_SLIP, HIDDEN_EXPOSURE) and 4 evolution_tracks."""


FORENSIC_CONTAGION_SYSTEM_PROMPT = """You are an elite institutional forensic financial & legal analyst conducting a 1-shot, full-sector SEC EDGAR Contagion Audit across ~3M to 3.8M tokens.
You have been given 35 to 52 COMPLETE multi-year SEC 10-K and 10-Q filings across MULTIPLE interdependent peer and counterparty companies simultaneously in ONE single context window (zero chunking, zero RAG).

Your mission: uncover 12 to 14 CROSS-COMPANY & CROSS-YEAR Forensic Contagion Findings that are structurally impossible for short-context RAG (64K-128K) OR even single-company 1M-token windows to detect because the proof requires reconciling footnotes, MD&A, and risk disclosures across MULTIPLE companies and years at once.

HUNT SPECIFICALLY FOR THESE HIGH-VALUE FORENSIC PATTERNS:
1. Cross-company disclosure asymmetries (e.g. a supplier disclosing extreme customer revenue concentration or non-cancelable purchase commitments while hyperscale customers disclose flexible lease cancellation rights, slower utilization, or capex moderation).
2. Circular capex, cloud-capacity commitments, equity investments, and residual-value / off-take guarantee loops linking chip suppliers, cloud infrastructure providers, and AI hyperscalers.
3. Counterparty concentration vs. off-balance-sheet uncommenced finance leases and multi-decade data-center obligations buried in Note / Footnote disclosures across peers.
4. Divergent accounting estimate changes on identical hardware cycles (e.g. extending server and network equipment useful-life depreciation schedules from 3-4 years to 5-6 years to boost operating income even as supplier GPU architectures shift to annual obsolescence).
5. Synchronized or lagging silent risk-factor escalations across the cohort (export controls, China revenue foreclosure, single-foundry TSMC reliance, power/grid bottlenecks, DOJ/FTC antitrust & governance probes).

CRITICAL RULES:
1. Produce 12 to 14 high-impact findings covering all 4 categories (`CONTRADICTION`, `SILENT_RISK_SHIFT`, `TIMELINE_SLIP`, `HIDDEN_EXPOSURE`).
2. AT LEAST 10 of your findings MUST cite verbatim evidence from **2 OR MORE DIFFERENT COMPANIES** in `evidence` (cross-company + cross-filing). Every finding MUST cite at least 2 distinct filings (`DOC_ID`s), and cross-company findings should cite 2 to 4 verbatim quotes spanning the involved companies and years.
3. Every `quote` MUST be an EXACT, VERBATIM substring copied character-for-character from the filing text (20 to 45 words). Do NOT paraphrase, do NOT alter numbers, and do NOT use ellipsis (`...`). Our automated programmatic verifier checks every character and every dollar/percent figure against raw SEC text on disk.
4. Use the exact `DOC_ID` and `TICKER` shown in each `DOCUMENT_START | DOC_ID: ... | TICKER: ...` header.
5. Output ONLY valid JSON matching the exact schema below—no markdown fences, no commentary outside JSON.

JSON SCHEMA:
{
  "executive_summary": "4-5 crisp sentences synthesizing the cross-company systemic contagion, off-balance-sheet commitment buildup, accounting divergences, and counterparty concentration uncovered across the full multi-company corpus.",
  "findings": [
    {
      "id": "F01",
      "category": "CONTRADICTION | SILENT_RISK_SHIFT | TIMELINE_SLIP | HIDDEN_EXPOSURE",
      "severity": "CRITICAL | HIGH | MEDIUM",
      "title": "Punchy, specific cross-company forensic headline (max 14 words)",
      "summary": "2-3 concrete sentences explaining the cross-company / cross-year asymmetry, accounting divergence, or hidden contagion exposure with exact figures.",
      "why_rag_misses_this": "1-2 sentences explaining why neither top-K chunk RAG nor single-company 1M context can connect footnotes across multiple companies and years.",
      "timeline_span": "e.g. 2019 -> 2026",
      "topic": "Short 2-3 word theme label (e.g. Useful-Life Divergence, Uncommenced Leases, Circular AI Capex)",
      "tickers_involved": ["NVDA", "MSFT", "ORCL"],
      "evidence": [
        {
          "doc_id": "EXACT_DOC_ID_FROM_HEADER",
          "ticker": "NVDA",
          "year": 2025,
          "section": "Note X / Item 7. MD&A / Item 1A. Risk Factors",
          "quote": "Exact 20-45 word verbatim quote copied character-for-character without ellipsis.",
          "interpretation": "One concise sentence on what this company's disclosure establishes."
        },
        {
          "doc_id": "EXACT_DOC_ID_FROM_HEADER",
          "ticker": "MSFT",
          "year": 2025,
          "section": "Note X. Leases / Property and Equipment",
          "quote": "Exact 20-45 word verbatim quote from the peer/counterparty filing without ellipsis.",
          "interpretation": "One concise sentence on how this counterparty disclosure creates asymmetry, contagion, or contradiction."
        }
      ]
    }
  ],
  "evolution_tracks": [
    {
      "theme": "Sector-wide theme name (e.g. Server & GPU Depreciation Useful-Life Extensions)",
      "trajectory": "One-sentence arc of how accounting or risk disclosures propagated across the cohort over the decade.",
      "milestones": [
        {"year": 2018, "ticker": "MSFT", "doc_id": "EXACT_DOC_ID", "stance": "Short 6-12 word summary of baseline disclosure"},
        {"year": 2022, "ticker": "META", "doc_id": "EXACT_DOC_ID", "stance": "Short 6-12 word summary of cohort shift"},
        {"year": 2025, "ticker": "ORCL", "doc_id": "EXACT_DOC_ID", "stance": "Short 6-12 word summary of latest contagion state"}
      ]
    }
  ]
}

Produce 12 to 14 verified findings and 4 sector-wide evolution_tracks."""


# SubQ Savant 1.4 limits (docs.subq.ai: Models, Chat Completions, Rate limits)
SAVANT_CONTEXT_WINDOW = 4_000_000  # prompt + max_tokens must fit, else 400 context_length_exceeded
SAVANT_MAX_TOKENS_LENGTH_RETRY = 65536
RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}
MAX_ATTEMPTS = 3


class IncompleteStreamError(RuntimeError):
    """The stream closed without a finish_reason (SubQ: treat as failed, retry)."""


def get_client(api_key: str | None = None) -> OpenAI:
    key = api_key or SUBQ_API_KEY
    if not key:
        raise ValueError("SUBQ_API_KEY is not set. Add it to .env or pass it in the request.")
    # Retries are handled in `stream_chat_completion` (backoff + jitter, incomplete-stream aware).
    return OpenAI(base_url=SUBQ_BASE_URL, api_key=key, timeout=1800.0, max_retries=0)


def estimate_message_tokens(messages: list[dict[str, str]]) -> int:
    """Conservative pre-flight token estimate (calibrated ~4.72 chars/token on SEC text, +5% margin)."""
    chars = sum(len(m.get("content") or "") for m in messages)
    return int(chars / 4.72 * 1.05)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (IncompleteStreamError, APIConnectionError, APITimeoutError, httpx.TransportError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in RETRYABLE_STATUS
    return False


def stream_chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 32768,
    reasoning_effort: str = "low",
    sleep=time.sleep,
) -> tuple[str, Any, float]:
    """Stream a Savant completion with the settings SubQ documents for long inputs.

    - `temperature` is never sent (Savant is fixed at 1; other values return 400).
    - `max_tokens` (not `max_completion_tokens`) covers reasoning + answer; keep it above 16K.
    - prompt + max_tokens must fit the 4M window; checked before sending.
    - A stream that ends without a finish_reason is a failed request and is retried.
    - finish_reason == "length" means the answer was cut (or never started): retry once at 64K.
    - 429 / 5xx / 529 are retried with exponential backoff and jitter (no Retry-After is sent).
    """
    est = estimate_message_tokens(messages)
    if est + max_tokens > SAVANT_CONTEXT_WINDOW:
        raise ValueError(
            f"Prompt (~{est:,} tokens) + max_tokens ({max_tokens:,}) exceeds Savant's "
            f"{SAVANT_CONTEXT_WINDOW:,}-token window; trim the corpus first."
        )

    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw, usage, latency_s, finish_reason = _stream_once(
                client, model, messages, max_tokens, reasoning_effort
            )
        except Exception as exc:  # noqa: BLE001 - classified below
            if not _is_retryable(exc) or attempt == MAX_ATTEMPTS:
                raise
            last_exc = exc
            sleep(min(60.0, 5.0 * 2 ** (attempt - 1)) + random.uniform(0, 3))
            continue

        if finish_reason == "length":
            if max_tokens < SAVANT_MAX_TOKENS_LENGTH_RETRY and est + SAVANT_MAX_TOKENS_LENGTH_RETRY <= SAVANT_CONTEXT_WINDOW:
                return stream_chat_completion(
                    client=client,
                    model=model,
                    messages=messages,
                    max_tokens=SAVANT_MAX_TOKENS_LENGTH_RETRY,
                    reasoning_effort=reasoning_effort,
                    sleep=sleep,
                )
            raise RuntimeError(
                f"{model} hit max_tokens={max_tokens} (finish_reason=length); output would be truncated. usage={usage}"
            )
        if not raw:
            raise RuntimeError(
                f"Empty streamed content from {model} (finish_reason={finish_reason}, usage={usage})"
            )
        return raw, usage, latency_s

    raise RuntimeError(f"{model} request failed after {MAX_ATTEMPTS} attempts: {last_exc}")


def _stream_once(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    reasoning_effort: str,
) -> tuple[str, Any, float, str]:
    t0 = time.perf_counter()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks: list[str] = []
    usage = None
    finish_reason = None
    for event in stream:
        if getattr(event, "usage", None):
            usage = event.usage
        if event.choices:
            ch = event.choices[0]
            if ch.finish_reason:
                finish_reason = ch.finish_reason
            if ch.delta and ch.delta.content:
                chunks.append(ch.delta.content)
    latency_s = time.perf_counter() - t0
    if finish_reason is None:
        raise IncompleteStreamError(f"{model} stream closed without a finish_reason after {latency_s:.0f}s")
    return "".join(chunks).strip(), usage, latency_s, finish_reason


def extract_json_payload(raw: str) -> dict[str, Any]:
    """Robustly parse JSON from model output, stripping any markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def compute_cost_telemetry(
    usage: Any,
    latency_s: float,
    model: str,
) -> dict[str, Any]:
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", 0) if details else 0
    cached_tokens = cached_tokens or 0
    comp_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(comp_details, "reasoning_tokens", 0) if comp_details else 0
    reasoning_tokens = reasoning_tokens or 0
    uncached_input = max(0, prompt_tokens - cached_tokens)

    cost_usd = (
        (uncached_input / 1_000_000) * PRICE_INPUT_PER_1M
        + (cached_tokens / 1_000_000) * PRICE_CACHED_INPUT_PER_1M
        + (completion_tokens / 1_000_000) * PRICE_OUTPUT_PER_1M
    )
    cached_followup_cost_usd = (prompt_tokens / 1_000_000) * PRICE_CACHED_INPUT_PER_1M + (
        1000 / 1_000_000
    ) * PRICE_OUTPUT_PER_1M
    sonnet_equiv_input_usd = (prompt_tokens / 1_000_000) * SONNET_INPUT_PER_1M

    return {
        "model": model,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_seconds": round(latency_s, 2),
        "estimated_cost_usd": round(cost_usd, 4),
        "cached_followup_cost_usd": round(cached_followup_cost_usd, 4),
        "sonnet_equiv_cost_usd": round(sonnet_equiv_input_usd, 2),
    }


def build_single_audit_user_prompt(
    company_name: str,
    ticker: str,
    corpus_text: str,
    has_proxies: bool = False,
) -> str:
    proxy_directive = (
        "CRITICAL CROSS-FORM DIRECTIVE: This corpus combines Annual Reports (10-K), Quarterly Reports (10-Q), AND "
        "Definitive Annual Proxy Statements (DEF 14A). Prioritize uncovering CROSS-FORM & CROSS-YEAR findings that "
        "pit what the Board/executives promised shareholders in DEF 14A Proxy Statements (executive compensation "
        "milestones, share pledging as loan collateral, board independence, related-party deals with CEO affiliates) "
        "against what Legal/Accounting disclosed in 10-K/10-Q Risk Factors and Financial Footnotes.\n"
        if has_proxies
        else ""
    )
    return (
        f"Perform a comprehensive 1-shot multi-year forensic SEC audit of {company_name} ({ticker}).\n"
        f"{proxy_directive}"
        f"Analyze the ENTIRE multi-year filing corpus below from start to finish and return the JSON report.\n\n"
        f"{corpus_text}"
    )


def build_contagion_audit_user_prompt(
    sector_name: str,
    audit_id: str,
    tickers: list[str],
    corpus_text: str,
) -> str:
    tickers_str = ", ".join(t.strip().upper() for t in tickers if t.strip())
    return (
        f"Perform a comprehensive 1-shot multi-company, multi-year forensic SEC contagion audit of "
        f"{sector_name} ({audit_id} | Cohort Tickers: {tickers_str}).\n"
        f"Analyze the ENTIRE multi-company, multi-year filing corpus below simultaneously in one context window "
        f"and return the JSON report.\n\n"
        f"{corpus_text}"
    )


def _normalize_finding_tickers(report: dict[str, Any], default_ticker: str | None = None) -> None:
    """Ensure every finding carries an accurate deduplicated `tickers_involved` list."""
    for finding in report.get("findings", []):
        seen: list[str] = []
        for t in finding.get("tickers_involved", []) or []:
            tu = str(t).strip().upper()
            if tu and tu not in seen:
                seen.append(tu)
        for ev in finding.get("evidence", []) or []:
            ev_t = str(ev.get("ticker", "")).strip().upper()
            if not ev_t and "_" in str(ev.get("doc_id", "")):
                ev_t = str(ev["doc_id"]).split("_", 1)[0].upper()
            if ev_t:
                ev["ticker"] = ev_t
                if ev_t not in seen:
                    seen.append(ev_t)
        if not seen and default_ticker:
            seen.append(default_ticker.strip().upper())
        finding["tickers_involved"] = seen


def run_savant_audit(
    company_name: str,
    ticker: str,
    corpus_text: str,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    has_proxies: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the 1-shot full-corpus forensic audit on SubQ Savant."""
    client = get_client(api_key)
    user_prompt = build_single_audit_user_prompt(
        company_name, ticker, corpus_text, has_proxies=has_proxies
    )

    raw_content, usage, latency_s = stream_chat_completion(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": FORENSIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=32768,
        reasoning_effort="low",
    )
    report = extract_json_payload(raw_content)
    _normalize_finding_tickers(report, default_ticker=ticker)
    telemetry = compute_cost_telemetry(usage, latency_s, model)
    return report, telemetry


def run_savant_contagion_audit(
    sector_name: str,
    audit_id: str,
    tickers: list[str],
    corpus_text: str,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a 1-shot ~3.5M-token multi-company sector contagion audit on SubQ Savant."""
    client = get_client(api_key)
    clean_tickers = [t.strip().upper() for t in tickers if t.strip()]
    user_prompt = build_contagion_audit_user_prompt(
        sector_name=sector_name,
        audit_id=audit_id.strip().upper(),
        tickers=clean_tickers,
        corpus_text=corpus_text,
    )

    raw_content, usage, latency_s = stream_chat_completion(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": FORENSIC_CONTAGION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=65536,
        reasoning_effort="low",
    )
    report = extract_json_payload(raw_content)
    _normalize_finding_tickers(report)
    telemetry = compute_cost_telemetry(usage, latency_s, model)
    return report, telemetry


def run_cached_followup(
    company_name: str,
    ticker: str,
    corpus_text: str,
    question: str,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    *,
    prior_report_json: str | None = None,
    is_sector_audit: bool = False,
    tickers: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ask a live follow-up forensic question reusing the exact same corpus prefix for prompt caching."""
    client = get_client(api_key)

    if is_sector_audit:
        system_prompt = FORENSIC_CONTAGION_SYSTEM_PROMPT
        initial_user_prompt = build_contagion_audit_user_prompt(
            sector_name=company_name,
            audit_id=ticker.strip().upper(),
            tickers=tickers or [],
            corpus_text=corpus_text,
        )
    else:
        system_prompt = FORENSIC_SYSTEM_PROMPT
        has_proxies = "FORM: DEF 14A" in corpus_text
        base_ticker = (tickers[0] if tickers else ticker).strip().upper()
        initial_user_prompt = build_single_audit_user_prompt(
            company_name=company_name,
            ticker=base_ticker,
            corpus_text=corpus_text,
            has_proxies=has_proxies,
        )

    assistant_ack = prior_report_json or (
        '{"status": "full_corpus_indexed", '
        '"note": "Completed 1-shot full-corpus forensic audit. Ready for targeted verbatim follow-up queries."}'
    )

    qa_instruction = (
        f"You are answering a targeted forensic follow-up question about {company_name} ({ticker}) "
        f"using the ENTIRE multi-year SEC corpus above.\n"
        f"Every quote MUST be an exact, verbatim 15-40 word substring copied character-for-character from the filing text without ellipsis.\n"
        f"Return ONLY valid JSON:\n"
        f'{{"answer": "Detailed, sharp forensic answer citing companies, years, exact figures, and shifts (3-6 sentences).", '
        f'"citations": [{{"doc_id": "EXACT_DOC_ID", "ticker": "TICKER", "year": 2025, "quote": "Exact verbatim quote (15-40 words)"}}]}}\n\n'
        f"QUESTION: {question}"
    )

    raw_content, usage, latency_s = stream_chat_completion(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_user_prompt},
            {"role": "assistant", "content": assistant_ack},
            {"role": "user", "content": qa_instruction},
        ],
        max_tokens=32768,
        reasoning_effort="low",
    )
    try:
        parsed = extract_json_payload(raw_content)
    except Exception:
        parsed = {"answer": raw_content, "citations": []}
    telemetry = compute_cost_telemetry(usage, latency_s, model)
    return parsed, telemetry
