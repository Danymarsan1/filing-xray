"""Empirical long-context validation studies for Filing X-Ray.

Provides deterministic and live-Savant helpers for:
1. Internal numerical, table, and baseline discrepancy discovery + ±1,800-char skeptical audit.
2. 1M-token frontier window vs. 3.74M-token full-window cohort ablation on BIGTECH_5.
3. `reasoning_effort="max"` vs. `"low"` ablation on point-in-time SEC enforcement backtest cases.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
import time
from typing import Any

from openai import RateLimitError

from .analyzer import (
    FORENSIC_CONTAGION_SYSTEM_PROMPT,
    FORENSIC_SYSTEM_PROMPT,
    _normalize_finding_tickers,
    build_contagion_audit_user_prompt,
    build_single_audit_user_prompt,
    compute_cost_telemetry,
    extract_json_payload,
    get_client,
    stream_chat_completion,
)


def _stream_with_concurrency_backoff(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    reasoning_effort: str,
    max_429_waits: int = 16,
    wait_seconds: float = 35.0,
) -> tuple[str, Any, float]:
    """Wrap `stream_chat_completion` with patient waits when 5M concurrent input token quota is shared."""
    for wait_idx in range(max_429_waits + 1):
        try:
            return stream_chat_completion(
                client=client,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
        except RateLimitError:
            if wait_idx == max_429_waits:
                raise
            time.sleep(wait_seconds)
    raise RuntimeError("Unreachable")
from .backtest import score_run
from .config import SUBQ_MODEL
from .context_metrics import _doc_layout, annotate_audit, finding_context_metrics, summarize
from .edgar import ensure_local_corpus, format_document_header
from .verifier import verify_audit_report, verify_quote_in_text


INTERNAL_DISCREPANCY_SYSTEM_PROMPT = """You are an elite forensic financial & legal analyst conducting a 1-shot, full-corpus SEC EDGAR audit.
You have been given MULTIPLE YEARS of complete SEC 10-K, 10-Q, and/or DEF 14A Proxy filings in ONE single context window (no chunking, no RAG).

Your mission: identify 8 to 10 candidate CROSS-FILING NUMERICAL OR BASELINE DISCREPANCIES where:
- Filing A states a specific quantifiable figure, table number, commitment, headcount, capex, RPO, lease figure, share/compensation figure, tax/legal accrual, or revenue/customer metric for a SPECIFIC historical period or date (e.g. FY2022, FY2023, FY2024, or as of a specific date), AND
- A later Filing B (or a DEF 14A Proxy vs. a 10-K/10-Q covering the EXACT SAME period, date, or transaction) states a DIFFERENT number or silently revises that historical period's number without calling it a formal restatement (or two cohort filings contradict each other on a shared quantifiable fact).

CRITICAL RULES:
1. Keep your internal reasoning concise and focused: pick 8 to 10 clear cross-filing numerical/baseline discrepancies and emit the JSON promptly.
2. Both quotes in each candidate MUST refer to the SAME historical period, date, or underlying event (not normal year-over-year growth and not an explicit stock split).
3. Every `quote` MUST be an EXACT, VERBATIM substring copied character-for-character from the filing text (20 to 45 words), with ZERO ellipsis (`...`).
4. Use the exact `DOC_ID` shown in each `DOCUMENT_START | DOC_ID: ...` header.
5. Output ONLY valid JSON matching the schema below—no markdown fences, no commentary outside JSON.

JSON SCHEMA:
{
  "candidates": [
    {
      "id": "C01",
      "discrepancy_type": "SILENT_HISTORICAL_REVISION | CROSS_FORM_PROXY_VS_10K_MISMATCH | FOOTNOTE_VS_MDA_MISMATCH | CROSS_FILING_BASELINE_CONTRADICTION",
      "title": "Specific headline naming the metric, shared period, and Filing A vs Filing B figures",
      "shared_period_or_subject": "Exact historical period, date, or event measured by both filings",
      "metric_name": "Exact metric name",
      "filing_a_value": "Exact figure stated in Filing A",
      "filing_b_value": "Exact figure stated in Filing B",
      "delta_description": "Exact numerical difference",
      "summary": "2-3 concrete sentences explaining what Filing A reported for that period, what Filing B reported for the exact same period/fact, and why the silent revision or discrepancy matters.",
      "tickers_involved": ["TICKER"],
      "evidence": [
        {
          "doc_id": "EXACT_DOC_ID_FILING_A",
          "ticker": "TICKER",
          "year": 2023,
          "section": "Item / Note / Proxy section",
          "quote": "Exact 20-45 word verbatim quote from Filing A without ellipsis.",
          "interpretation": "One concise sentence on what Filing A states for that period/fact."
        },
        {
          "doc_id": "EXACT_DOC_ID_FILING_B",
          "ticker": "TICKER",
          "year": 2024,
          "section": "Item / Note / Proxy section",
          "quote": "Exact 20-45 word verbatim quote from Filing B without ellipsis.",
          "interpretation": "One concise sentence on how Filing B states a different figure for the same period/fact."
        }
      ]
    }
  ]
}"""


def build_internal_discrepancy_user_prompt(
    audit_label: str,
    audit_id: str,
    corpus_text: str,
) -> str:
    return (
        f"Perform a 1-shot numerical and baseline discrepancy audit across {audit_label} ({audit_id}).\n"
        f"Find 8 to 10 concrete cases where two filings in the corpus below state different numbers for the "
        f"exact same historical period, date, or transaction (such as silent prior-year comparative column revisions "
        f"in 10-K/10-Q footnotes & MD&A, or DEF 14A proxy figures differing from 10-K/10-Q figures for the same year).\n"
        f"Return ONLY the JSON report.\n\n"
        f"{corpus_text}"
    )


def extract_surrounding_window(
    raw_text: str,
    char_offset: int,
    matched_excerpt: str = "",
    radius: int = 1800,
) -> dict[str, Any]:
    """Extract `±radius` characters around `char_offset` in raw filing text on disk for skeptical human-grade review."""
    if not raw_text or char_offset < 0:
        return {"start": -1, "end": -1, "window_text": ""}
    match_len = len(matched_excerpt) if matched_excerpt else 180
    start = max(0, char_offset - radius)
    end = min(len(raw_text), char_offset + match_len + radius)
    return {
        "start": start,
        "end": end,
        "radius_chars": radius,
        "window_text": raw_text[start:end],
    }


def run_internal_discrepancy_pass(
    audit_id: str,
    showcase_payload: dict[str, Any],
    *,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    reasoning_effort: str = "low",
    max_tokens: int = 131072,
) -> dict[str, Any]:
    """Run one Savant discovery pass over `audit_id` and programmatically verify every candidate quote."""
    corpus_text, raw_map, doc_meta_map = ensure_local_corpus(audit_id, showcase_payload=showcase_payload)
    client = get_client(api_key)
    label = showcase_payload.get("company_name", audit_id)
    user_prompt = build_internal_discrepancy_user_prompt(label, audit_id, corpus_text)

    raw_content, usage, latency_s = _stream_with_concurrency_backoff(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": INTERNAL_DISCREPANCY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    parsed = extract_json_payload(raw_content)
    candidates = parsed.get("candidates", [])
    report_like = {"findings": candidates}
    _normalize_finding_tickers(
        report_like,
        default_ticker=None if showcase_payload.get("is_sector_audit") else showcase_payload.get("ticker", audit_id),
    )
    verified_report = verify_audit_report(report_like, raw_map, doc_meta_map)
    telemetry = compute_cost_telemetry(usage, latency_s, model)

    audit_shell = {
        "ticker": audit_id,
        "company_name": label,
        "is_sector_audit": bool(showcase_payload.get("is_sector_audit", False)),
        "filings": showcase_payload.get("filings", []),
        "telemetry": telemetry,
        "report": verified_report,
    }
    layout = _doc_layout(audit_shell)
    for cand in verified_report.get("findings", []):
        cand["context_metrics"] = finding_context_metrics(cand, layout)
        for ev in cand.get("evidence", []):
            if ev.get("verified") and ev.get("doc_id") in raw_map:
                win = extract_surrounding_window(
                    raw_map[ev["doc_id"]],
                    int(ev.get("char_offset", -1)),
                    str(ev.get("matched_excerpt", "")),
                    radius=1800,
                )
                ev["audit_window_start"] = win["start"]
                ev["audit_window_end"] = win["end"]
                ev["surrounding_3600_chars"] = win["window_text"]

    return {
        "audit_id": audit_id,
        "telemetry": telemetry,
        "verification_stats": verified_report.get("verification_stats", {}),
        "candidates": verified_report.get("findings", []),
    }


def calibrate_bpe_chars_per_token(showcase_payload: dict[str, Any]) -> float:
    """Compute exact empirical chars-per-BPE-token from a completed showcase run's telemetry."""
    is_sector = bool(showcase_payload.get("is_sector_audit", False))
    total_chars = 0
    for idx, fm in enumerate(showcase_payload.get("filings", [])):
        hdr = format_document_header(fm, is_sector_audit=is_sector)
        total_chars += len(hdr) + int(fm.get("chars", 0)) + (1 if idx > 0 else 0)
    prompt_tokens = int(showcase_payload.get("telemetry", {}).get("prompt_tokens", 0))
    if prompt_tokens <= 0:
        return 4.72
    return total_chars / prompt_tokens


def _annotated_filings_with_bpe(showcase_payload: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    ratio = calibrate_bpe_chars_per_token(showcase_payload)
    is_sector = bool(showcase_payload.get("is_sector_audit", False))
    out: list[dict[str, Any]] = []
    for fm in showcase_payload.get("filings", []):
        item = dict(fm)
        hdr = format_document_header(item, is_sector_audit=is_sector)
        full_chars = len(hdr) + int(item.get("chars", 0)) + 1
        item["calibrated_bpe_tokens"] = round(full_chars / ratio)
        out.append(item)
    return out, ratio


def select_1m_strict_per_company_window(
    showcase_payload: dict[str, Any],
    tickers: list[str],
    per_company_cap_tokens: int = 200_000,
) -> list[dict[str, Any]]:
    """Select each company's most recent complete filings strictly <= `per_company_cap_tokens`."""
    filings, _ = _annotated_filings_with_bpe(showcase_payload)
    selected_ids: set[str] = set()
    for t in tickers:
        tu = t.strip().upper()
        t_fls = sorted(
            [f for f in filings if str(f.get("ticker", "")).upper() == tu],
            key=lambda x: x["filing_date"],
            reverse=True,
        )
        used = 0
        for f in t_fls:
            if used + f["calibrated_bpe_tokens"] <= per_company_cap_tokens:
                selected_ids.add(f["doc_id"])
                used += f["calibrated_bpe_tokens"]
    return [f for f in filings if f["doc_id"] in selected_ids]


def select_1m_balanced_window(
    showcase_payload: dict[str, Any],
    tickers: list[str],
    per_company_base_tokens: int = 200_000,
    total_budget_tokens: int = 995_000,
) -> list[dict[str, Any]]:
    """Fair 1.0M-token recent-first cohort window (~200K/company base + lowest-allocation slack fill up to ~995K).

    Preserves the exact manifest ordering of `showcase_payload['filings']` (chronological within each ticker).
    """
    filings, _ = _annotated_filings_with_bpe(showcase_payload)
    clean_tickers = [t.strip().upper() for t in tickers]
    base_selected = select_1m_strict_per_company_window(
        showcase_payload, clean_tickers, per_company_cap_tokens=per_company_base_tokens
    )
    selected_ids = {f["doc_id"] for f in base_selected}
    used_by_t = {
        t: sum(f["calibrated_bpe_tokens"] for f in filings if f["ticker"].upper() == t and f["doc_id"] in selected_ids)
        for t in clean_tickers
    }
    remaining_by_t = {
        t: sorted(
            [f for f in filings if f["ticker"].upper() == t and f["doc_id"] not in selected_ids],
            key=lambda x: x["filing_date"],
            reverse=True,
        )
        for t in clean_tickers
    }

    while True:
        total_used = sum(used_by_t.values())
        candidates = [
            t
            for t in clean_tickers
            if remaining_by_t[t] and total_used + remaining_by_t[t][0]["calibrated_bpe_tokens"] <= total_budget_tokens
        ]
        if not candidates:
            break
        best_t = min(candidates, key=lambda t: used_by_t[t])
        nxt = remaining_by_t[best_t].pop(0)
        selected_ids.add(nxt["doc_id"])
        used_by_t[best_t] += nxt["calibrated_bpe_tokens"]

    return [f for f in filings if f["doc_id"] in selected_ids]


def select_1m_chronological_tail_window(
    showcase_payload: dict[str, Any],
    total_budget_tokens: int = 995_000,
) -> list[dict[str, Any]]:
    """Alternative deterministic cut: most recent complete filings across the entire cohort up to ~1.0M tokens."""
    filings, _ = _annotated_filings_with_bpe(showcase_payload)
    selected_ids: set[str] = set()
    used = 0
    for f in sorted(filings, key=lambda x: (x["filing_date"], x["doc_id"]), reverse=True):
        if used + f["calibrated_bpe_tokens"] <= total_budget_tokens:
            selected_ids.add(f["doc_id"])
            used += f["calibrated_bpe_tokens"]
    return [f for f in filings if f["doc_id"] in selected_ids]


def compute_deterministic_survival(
    showcase_payload: dict[str, Any],
    selected_filings: list[dict[str, Any]],
    tickers: list[str],
) -> dict[str, Any]:
    """Deterministic (no-LLM-judge) survival analysis of full-window findings & quotes inside a 1M window."""
    selected_ids = {f["doc_id"] for f in selected_filings}
    all_filings = showcase_payload.get("filings", [])
    clean_tickers = [t.strip().upper() for t in tickers]

    per_company_summary = {}
    for t in clean_tickers:
        full_t = [f for f in all_filings if str(f.get("ticker", "")).upper() == t]
        kept_t = [f for f in selected_filings if str(f.get("ticker", "")).upper() == t]
        per_company_summary[t] = {
            "filings_kept": len(kept_t),
            "filings_total_4m": len(full_t),
            "filings_dropped": len(full_t) - len(kept_t),
            "earliest_filing_kept": min((f["filing_date"] for f in kept_t), default=None),
            "latest_filing_kept": max((f["filing_date"] for f in kept_t), default=None),
            "earliest_filing_4m": min((f["filing_date"] for f in full_t), default=None),
            "calibrated_bpe_tokens": sum(int(f.get("calibrated_bpe_tokens", 0)) for f in kept_t),
            "est_tokens": sum(int(f.get("est_tokens", 0)) for f in kept_t),
            "kept_doc_ids": [f["doc_id"] for f in kept_t],
            "dropped_doc_ids": [f["doc_id"] for f in full_t if f["doc_id"] not in selected_ids],
        }

    findings = showcase_payload.get("report", {}).get("findings", [])
    surviving_findings: list[dict[str, Any]] = []
    severed_findings: list[dict[str, Any]] = []
    total_quotes = 0
    surviving_quotes = 0

    for fnd in findings:
        evs = fnd.get("evidence", [])
        total_quotes += len(evs)
        kept_evs = [e for e in evs if e.get("doc_id") in selected_ids]
        dropped_evs = [e for e in evs if e.get("doc_id") not in selected_ids]
        surviving_quotes += len(kept_evs)

        entry = {
            "id": fnd["id"],
            "title": fnd.get("title", ""),
            "category": fnd.get("category", ""),
            "timeline_span": fnd.get("timeline_span", ""),
            "tickers_involved": fnd.get("tickers_involved", []),
            "evidence_span_tokens_in_4m": fnd.get("context_metrics", {}).get("evidence_span_tokens", 0),
            "quotes_total": len(evs),
            "quotes_surviving_1m": len(kept_evs),
            "quotes_truncated_1m": len(dropped_evs),
            "surviving_doc_ids": [e.get("doc_id") for e in kept_evs],
            "truncated_doc_ids": [e.get("doc_id") for e in dropped_evs],
        }
        if len(dropped_evs) == 0 and len(evs) > 0:
            surviving_findings.append(entry)
        else:
            entry["truncation_mechanism"] = (
                "100% of cited baseline filings fall outside the 1M window"
                if len(kept_evs) == 0
                else f"Cross-year/cross-company link severed: {len(dropped_evs)}/{len(evs)} cited baseline quotes fall in truncated older filings"
            )
            severed_findings.append(entry)

    return {
        "filings_kept": len(selected_filings),
        "filings_total_4m": len(all_filings),
        "filings_dropped": len(all_filings) - len(selected_filings),
        "calibrated_bpe_tokens_est": sum(int(f.get("calibrated_bpe_tokens", 0)) for f in selected_filings),
        "raw_est_tokens": sum(int(f.get("est_tokens", 0)) for f in selected_filings),
        "findings_total_4m": len(findings),
        "findings_surviving_1m_deterministic": len(surviving_findings),
        "findings_severed_1m_deterministic": len(severed_findings),
        "finding_survival_rate_pct": round((len(surviving_findings) / len(findings)) * 100, 1) if findings else 0.0,
        "quotes_total_4m": total_quotes,
        "quotes_surviving_1m": surviving_quotes,
        "quotes_truncated_1m": total_quotes - surviving_quotes,
        "quote_survival_rate_pct": round((surviving_quotes / total_quotes) * 100, 1) if total_quotes else 0.0,
        "per_company_allocation": per_company_summary,
        "surviving_findings": surviving_findings,
        "severed_findings": severed_findings,
    }


def run_live_1m_contagion_ablation(
    showcase_payload: dict[str, Any],
    selected_filings: list[dict[str, Any]],
    tickers: list[str],
    *,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    reasoning_effort: str = "low",
    max_tokens: int = 65536,
) -> dict[str, Any]:
    """Run a live Savant contagion audit on the 1M-token subset with identical system prompt and verification."""
    clean_filings = [
        {k: v for k, v in f.items() if k != "calibrated_bpe_tokens"}
        for f in selected_filings
    ]
    subset_shell = {
        **showcase_payload,
        "filings": clean_filings,
    }
    audit_id = str(showcase_payload.get("ticker", "BIGTECH_5")).strip().upper()
    sector_name = str(showcase_payload.get("company_name", audit_id))

    corpus_text, raw_map, doc_meta_map = ensure_local_corpus(audit_id, showcase_payload=subset_shell)
    client = get_client(api_key)
    user_prompt = build_contagion_audit_user_prompt(
        sector_name=sector_name,
        audit_id=audit_id,
        tickers=tickers,
        corpus_text=corpus_text,
    )
    raw_content, usage, latency_s = _stream_with_concurrency_backoff(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": FORENSIC_CONTAGION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    report = extract_json_payload(raw_content)
    _normalize_finding_tickers(report)
    report = verify_audit_report(report, raw_map, doc_meta_map)
    telemetry = compute_cost_telemetry(usage, latency_s, model)

    run_payload = {
        "ticker": f"{audit_id}_1M_ABLATION",
        "company_name": sector_name,
        "is_sector_audit": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "filings": clean_filings,
        "telemetry": telemetry,
        "report": report,
    }
    annotate_audit(run_payload)
    run_payload["context_summary"] = summarize(run_payload)
    return run_payload


def run_backtest_reasoning_effort_variant(
    low_run_payload: dict[str, Any],
    case: dict[str, Any],
    *,
    reasoning_effort: str = "max",
    max_tokens: int = 65536,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
) -> dict[str, Any]:
    """Re-pack the exact pre-cutoff filings from a Phase 1 backtest run and execute at `reasoning_effort`."""
    rid = f"{low_run_payload['run_id']}__effort_{reasoning_effort}"
    corpus_text, raw_map, doc_meta_map = ensure_local_corpus(
        low_run_payload["run_id"],
        showcase_payload=low_run_payload,
    )
    client = get_client(api_key)
    user_prompt = build_single_audit_user_prompt(
        company_name=low_run_payload["company_name"],
        ticker=low_run_payload["ticker"],
        corpus_text=corpus_text,
        has_proxies=False,
    )

    raw_content, usage, latency_s = _stream_with_concurrency_backoff(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": FORENSIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
    )
    report = extract_json_payload(raw_content)
    _normalize_finding_tickers(report, default_ticker=low_run_payload["ticker"])
    report = verify_audit_report(report, raw_map, doc_meta_map)
    telemetry = compute_cost_telemetry(usage, latency_s, model)

    variant_payload: dict[str, Any] = {
        "run_id": rid,
        "case_id": case["id"],
        "is_control": bool(low_run_payload.get("is_control", False)),
        "ticker": low_run_payload["ticker"],
        "company_name": low_run_payload["company_name"],
        "cik": low_run_payload.get("cik", ""),
        "is_sector_audit": False,
        "filed_before": low_run_payload["filed_before"],
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "filings": low_run_payload["filings"],
        "telemetry": telemetry,
        "report": report,
    }
    annotate_audit(variant_payload)
    variant_payload["context_summary"] = summarize(variant_payload)
    variant_payload["score"] = score_run(variant_payload, case)
    return variant_payload
