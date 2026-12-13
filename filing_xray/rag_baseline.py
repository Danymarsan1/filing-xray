"""Reproducible 2-Tier BM25 RAG Scaling Benchmark (64K Single-Query + 128K Multi-Query RRF) vs Full-Context Savant."""

from __future__ import annotations

from dataclasses import asdict
import re
from typing import Any

from rank_bm25 import BM25Okapi

from .analyzer import (
    FORENSIC_CONTAGION_SYSTEM_PROMPT,
    FORENSIC_SYSTEM_PROMPT,
    compute_cost_telemetry,
    extract_json_payload,
    get_client,
    stream_chat_completion,
)
from .config import SUBQ_MODEL
from .edgar import CHARS_PER_TOKEN, FilingDoc
from .verifier import verify_audit_report

RAG_QUERY = (
    "risk factors material changes contradictions timeline delays autonomous driving "
    "litigation regulatory investigations supply chain concentration tariff accounting "
    "estimates governance key personnel commitments capital expenditures warranty"
)

RAG_128K_SUBQUERIES: list[str] = [
    # 1. Off-balance-sheet guarantees, purchase obligations & lease commitments
    (
        "off-balance-sheet guarantees non-cancelable purchase obligations uncommenced finance leases "
        "data center capacity commitments residual value contractual obligations backlog"
    ),
    # 2. Customer concentration, related-party deals & strategic equity stakes
    (
        "customer concentration major customers percentage of revenue related-party transactions "
        "strategic equity investments cloud credits circular financing counterparty"
    ),
    # 3. Depreciation useful-life estimates, goodwill & warranty reserves
    (
        "server network equipment useful life depreciation estimate change years accounting estimates "
        "goodwill impairment warranty reserves inventory purchase commitments"
    ),
    # 4. Export controls, China foreclosure, tariffs & single-foundry reliance
    (
        "export controls licensing requirements China restrictions semiconductor tariffs "
        "single-source foundry TSMC supply chain concentration geopolitical risk"
    ),
    # 5. Product roadmap delays, autonomous/AI cloud capex & margin compression
    (
        "product roadmap timeline delays autonomous driving AI infrastructure capital expenditures "
        "gross margin compression capacity constraints commercialization rollout"
    ),
    # 6. DOJ/SEC/governance probes, key-person risk & material litigation
    (
        "Department of Justice SEC investigation subpoena antitrust regulatory scrutiny "
        "material litigation class action corporate governance key personnel dependency"
    ),
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", text.lower())


def _chunk_corpus(
    docs: list[FilingDoc],
    raw_map: dict[str, str],
    chunk_words: int = 450,
    overlap_words: int = 60,
) -> tuple[list[dict[str, Any]], list[list[str]]]:
    chunks: list[dict[str, Any]] = []
    tokenized_chunks: list[list[str]] = []
    step = max(1, chunk_words - overlap_words)

    for d in docs:
        raw_txt = raw_map.get(d.doc_id, "")
        if not raw_txt:
            continue
        words = raw_txt.split()
        for i in range(0, len(words), step):
            chunk_text = " ".join(words[i : i + chunk_words])
            if len(chunk_text) < 200:
                continue
            chunks.append(
                {
                    "doc_id": d.doc_id,
                    "ticker": d.ticker,
                    "company_name": d.company_name,
                    "year": d.year,
                    "form": d.form,
                    "filing_date": d.filing_date,
                    "text": chunk_text,
                }
            )
            tokenized_chunks.append(_tokenize(chunk_text))

    return chunks, tokenized_chunks


def _pack_ranked_chunks(
    chunks: list[dict[str, Any]],
    ranked_indices: list[int],
    token_budget: int,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    selected_parts: list[str] = []
    used_tokens = 0
    years_covered: set[int] = set()
    tickers_covered: set[str] = set()
    docs_covered: set[str] = set()
    selected_count = 0

    for idx in ranked_indices:
        ch = chunks[idx]
        est_tok = int(len(ch["text"]) / CHARS_PER_TOKEN) + 32
        if used_tokens + est_tok > token_budget:
            continue
        ticker_tag = f"TICKER: {ch['ticker']} | " if ch.get("ticker") else ""
        selected_parts.append(
            f"DOCUMENT_START | DOC_ID: {ch['doc_id']} | {ticker_tag}FORM: {ch['form']} | "
            f"FISCAL_YEAR: {ch['year']} | FILED: {ch['filing_date']}\n{ch['text']}"
        )
        used_tokens += est_tok
        years_covered.add(ch["year"])
        if ch.get("ticker"):
            tickers_covered.add(ch["ticker"])
        docs_covered.add(ch["doc_id"])
        selected_count += 1
        if used_tokens >= token_budget - 400:
            break

    rag_meta: dict[str, Any] = {
        "total_chunks_indexed": len(chunks),
        "chunks_retrieved": selected_count,
        "docs_covered": len(docs_covered),
        "token_budget": token_budget,
        "est_rag_tokens": used_tokens,
        "years_covered": sorted(years_covered),
        "tickers_covered": sorted(tickers_covered),
    }
    if extra_meta:
        rag_meta.update(extra_meta)
    return "\n\n---\n\n".join(selected_parts), rag_meta


def build_rag_64k_context(
    docs: list[FilingDoc],
    raw_map: dict[str, str],
    token_budget: int = 64_000,
    chunk_words: int = 450,
    overlap_words: int = 60,
) -> tuple[str, dict[str, Any]]:
    """Chunk the corpus and retrieve top-K single-query BM25 chunks up to `token_budget` tokens."""
    chunks, tokenized_chunks = _chunk_corpus(docs, raw_map, chunk_words, overlap_words)
    if not chunks:
        return "", {
            "total_chunks_indexed": 0,
            "chunks_retrieved": 0,
            "docs_covered": 0,
            "token_budget": token_budget,
            "est_rag_tokens": 0,
            "years_covered": [],
            "tickers_covered": [],
            "retrieval_strategy": "BM25 Single-Query",
        }

    bm25 = BM25Okapi(tokenized_chunks)
    scores = bm25.get_scores(_tokenize(RAG_QUERY))
    ranked_indices = sorted(range(len(chunks)), key=lambda idx: scores[idx], reverse=True)
    return _pack_ranked_chunks(
        chunks,
        ranked_indices,
        token_budget=token_budget,
        extra_meta={"retrieval_strategy": "BM25 Single-Query"},
    )


def build_rag_128k_multiquery_context(
    docs: list[FilingDoc],
    raw_map: dict[str, str],
    token_budget: int = 128_000,
    chunk_words: int = 450,
    overlap_words: int = 60,
    rrf_k: int = 60,
) -> tuple[str, dict[str, Any]]:
    """Retrieve across 6 distinct forensic sub-queries fused with Reciprocal Rank Fusion (RRF, k=60) up to 128K tokens."""
    chunks, tokenized_chunks = _chunk_corpus(docs, raw_map, chunk_words, overlap_words)
    if not chunks:
        return "", {
            "total_chunks_indexed": 0,
            "chunks_retrieved": 0,
            "docs_covered": 0,
            "token_budget": token_budget,
            "est_rag_tokens": 0,
            "years_covered": [],
            "tickers_covered": [],
            "num_subqueries": len(RAG_128K_SUBQUERIES),
            "retrieval_strategy": f"Multi-Query BM25 + RRF (k={rrf_k})",
        }

    bm25 = BM25Okapi(tokenized_chunks)
    rrf_scores = [0.0] * len(chunks)

    for sq in RAG_128K_SUBQUERIES:
        scores = bm25.get_scores(_tokenize(sq))
        ranked = sorted(range(len(chunks)), key=lambda idx: scores[idx], reverse=True)
        for rank_pos, chunk_idx in enumerate(ranked, start=1):
            rrf_scores[chunk_idx] += 1.0 / (rrf_k + rank_pos)

    fused_indices = sorted(range(len(chunks)), key=lambda idx: rrf_scores[idx], reverse=True)
    return _pack_ranked_chunks(
        chunks,
        fused_indices,
        token_budget=token_budget,
        extra_meta={
            "num_subqueries": len(RAG_128K_SUBQUERIES),
            "retrieval_strategy": f"Multi-Query BM25 + RRF (k={rrf_k})",
        },
    )


def evaluate_rag_vs_savant(
    savant_findings: list[dict[str, Any]],
    rag_findings: list[dict[str, Any]],
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    *,
    tier_label: str = "64K BM25 RAG",
    caught_field: str = "caught_by_rag",
    reason_field: str = "rag_miss_reason",
) -> dict[str, Any]:
    """Compare verified Savant full-context findings against what a RAG baseline tier managed to uncover."""
    client = get_client(api_key)

    s_brief = [
        {
            "id": f.get("id"),
            "title": f.get("title"),
            "topic": f.get("topic"),
            "timeline_span": f.get("timeline_span"),
            "tickers_involved": f.get("tickers_involved", []),
            "summary": f.get("summary"),
        }
        for f in savant_findings
    ]
    r_brief = [
        {
            "id": f.get("id"),
            "title": f.get("title"),
            "topic": f.get("topic"),
            "timeline_span": f.get("timeline_span"),
            "tickers_involved": f.get("tickers_involved", []),
            "summary": f.get("summary"),
            "evidence_docs": sorted(
                {ev.get("doc_id") for ev in f.get("evidence", []) if ev.get("doc_id")}
            ),
            "evidence_years": sorted(
                {ev.get("year") for ev in f.get("evidence", []) if ev.get("year")}
            ),
        }
        for f in rag_findings
    ]

    prompt = (
        f"You are an impartial benchmark evaluator comparing a Full-Context (1M-3.7M tokens) forensic SEC audit "
        f"against a {tier_label} baseline audit on the exact same SEC filings and model.\n\n"
        f"For EACH finding in `full_context_findings`, determine whether `rag_findings` caught the SAME "
        f"specific multi-year (and, for multi-company findings, cross-company) contradiction/shift with supporting multi-filing evidence.\n"
        f"Mark `caught_by_rag`: true ONLY if RAG identified the same specific cross-year/cross-company contradiction or exposure "
        f"(not merely mentioning a general topic from a single filing).\n\n"
        f"Return ONLY valid JSON:\n"
        f'{{"comparisons": [{{"finding_id": "F01", "caught_by_rag": false, "reason": "One concise sentence explaining what {tier_label} missed or caught."}}]}}\n\n'
        f"full_context_findings:\n{s_brief}\n\n"
        f"rag_findings:\n{r_brief}"
    )

    raw_eval, _, _ = stream_chat_completion(
        client=client,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=32768,
        reasoning_effort="low",
    )
    parsed = extract_json_payload(raw_eval)
    comp_map = {c["finding_id"]: c for c in parsed.get("comparisons", []) if "finding_id" in c}

    caught = 0
    for f in savant_findings:
        fid = f.get("id", "")
        c = comp_map.get(
            fid,
            {"caught_by_rag": False, "reason": f"Not retrieved in {tier_label} top-K window."},
        )
        is_caught = bool(c.get("caught_by_rag", False))
        f[caught_field] = is_caught
        f[reason_field] = c.get("reason", "")
        if is_caught:
            caught += 1

    total = len(savant_findings)
    return {
        "savant_findings_count": total,
        "rag_caught_count": caught,
        "rag_missed_count": total - caught,
        "rag_recall_pct": round((caught / total) * 100, 1) if total else 0.0,
        "rag_raw_findings_count": len(rag_findings),
    }


def _run_rag_generation(
    client: Any,
    model: str,
    company_name: str,
    ticker: str,
    rag_context: str,
    is_sector_audit: bool,
    tickers: list[str] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if is_sector_audit:
        sys_prompt = FORENSIC_CONTAGION_SYSTEM_PROMPT
        tickers_str = ", ".join(tickers or [])
        user_prompt = (
            f"Perform a comprehensive multi-company, multi-year forensic SEC contagion audit of "
            f"{company_name} ({ticker} | Cohort Tickers: {tickers_str}).\n"
            f"Analyze the retrieved SEC filing excerpts below and return the JSON report.\n\n"
            f"{rag_context}"
        )
    else:
        sys_prompt = FORENSIC_SYSTEM_PROMPT
        user_prompt = (
            f"Perform a comprehensive multi-year forensic SEC audit of {company_name} ({ticker}).\n"
            f"Analyze the retrieved SEC filing excerpts below and return the JSON report.\n\n"
            f"{rag_context}"
        )

    raw_rag, usage, latency_s = stream_chat_completion(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=32768,
        reasoning_effort="low",
    )
    telemetry = compute_cost_telemetry(usage, latency_s, model)
    try:
        rag_report = extract_json_payload(raw_rag)
    except Exception:
        rag_report = {"findings": []}
    return rag_report, telemetry


def run_rag_64k_benchmark(
    company_name: str,
    ticker: str,
    docs: list[FilingDoc],
    raw_map: dict[str, str],
    savant_report: dict[str, Any],
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    include_128k_tier: bool = True,
    doc_meta_map: dict[str, dict[str, Any]] | None = None,
    is_sector_audit: bool = False,
    tickers: list[str] | None = None,
    savant_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """Run the 2-tier BM25 RAG scaling benchmark (64K Single-Query + 128K Multi-Query RRF) vs Full-Context Savant."""
    meta_lookup = doc_meta_map or {d.doc_id: asdict(d) for d in docs}
    client = get_client(api_key)

    # Tier 1: 64K Single-Query BM25 RAG
    rag_64k_context, rag_64k_meta = build_rag_64k_context(docs, raw_map, token_budget=64_000)
    rag_64k_report, rag_64k_telemetry = _run_rag_generation(
        client=client,
        model=model,
        company_name=company_name,
        ticker=ticker,
        rag_context=rag_64k_context,
        is_sector_audit=is_sector_audit,
        tickers=tickers,
    )
    if raw_map:
        rag_64k_report = verify_audit_report(rag_64k_report, raw_map, meta_lookup)
    rag_64k_verified_pct = (
        rag_64k_report.get("verification_stats", {}).get("verification_rate_pct", 0.0)
    )
    rag_64k_findings = rag_64k_report.get("findings", [])

    scorecard_64k = evaluate_rag_vs_savant(
        savant_report.get("findings", []),
        rag_64k_findings,
        api_key=api_key,
        model=model,
        tier_label="64K Single-Query BM25 RAG",
        caught_field="caught_by_rag",
        reason_field="rag_miss_reason",
    )
    scorecard_64k["rag_verified_quotes_pct"] = rag_64k_verified_pct

    total_findings = scorecard_64k["savant_findings_count"]
    savant_verified_pct = (
        savant_report.get("verification_stats", {}).get("verification_rate_pct", 100.0)
    )
    full_tokens = savant_prompt_tokens or sum(d.est_tokens for d in docs)

    scaling_curve: list[dict[str, Any]] = [
        {
            "tier_id": "rag_64k_single",
            "label": "64K Single-Query BM25 RAG",
            "prompt_tokens": rag_64k_telemetry.get("prompt_tokens") or rag_64k_meta["est_rag_tokens"],
            "caught_count": scorecard_64k["rag_caught_count"],
            "total_findings": total_findings,
            "recall_pct": scorecard_64k["rag_recall_pct"],
            "verified_quotes_pct": rag_64k_verified_pct,
            "chunks_retrieved": rag_64k_meta["chunks_retrieved"],
        }
    ]

    tier_128k_payload: dict[str, Any] | None = None
    if include_128k_tier:
        # Tier 2: 128K Multi-Query RRF BM25 RAG
        rag_128k_context, rag_128k_meta = build_rag_128k_multiquery_context(
            docs, raw_map, token_budget=128_000
        )
        rag_128k_report, rag_128k_telemetry = _run_rag_generation(
            client=client,
            model=model,
            company_name=company_name,
            ticker=ticker,
            rag_context=rag_128k_context,
            is_sector_audit=is_sector_audit,
            tickers=tickers,
        )
        if raw_map:
            rag_128k_report = verify_audit_report(rag_128k_report, raw_map, meta_lookup)
        rag_128k_verified_pct = (
            rag_128k_report.get("verification_stats", {}).get("verification_rate_pct", 0.0)
        )
        rag_128k_findings = rag_128k_report.get("findings", [])

        scorecard_128k = evaluate_rag_vs_savant(
            savant_report.get("findings", []),
            rag_128k_findings,
            api_key=api_key,
            model=model,
            tier_label="128K Multi-Query RRF BM25 RAG",
            caught_field="caught_by_rag_128k",
            reason_field="rag_128k_reason",
        )
        scorecard_128k["rag_verified_quotes_pct"] = rag_128k_verified_pct

        tier_128k_payload = {
            "rag_meta": rag_128k_meta,
            "rag_telemetry": rag_128k_telemetry,
            "scorecard": scorecard_128k,
            "rag_findings_sample": rag_128k_findings[:5],
        }
        scaling_curve.append(
            {
                "tier_id": "rag_128k_multiquery",
                "label": "128K Multi-Query RRF RAG (6 Queries)",
                "prompt_tokens": rag_128k_telemetry.get("prompt_tokens")
                or rag_128k_meta["est_rag_tokens"],
                "caught_count": scorecard_128k["rag_caught_count"],
                "total_findings": total_findings,
                "recall_pct": scorecard_128k["rag_recall_pct"],
                "verified_quotes_pct": rag_128k_verified_pct,
                "chunks_retrieved": rag_128k_meta["chunks_retrieved"],
            }
        )

    scaling_curve.append(
        {
            "tier_id": "savant_full_context",
            "label": "Savant 1-Shot Full Context (Zero RAG)",
            "prompt_tokens": full_tokens,
            "caught_count": total_findings,
            "total_findings": total_findings,
            "recall_pct": 100.0 if total_findings else 0.0,
            "verified_quotes_pct": savant_verified_pct,
            "chunks_retrieved": 0,
        }
    )

    result: dict[str, Any] = {
        "rag_meta": rag_64k_meta,
        "rag_telemetry": rag_64k_telemetry,
        "scorecard": scorecard_64k,
        "rag_findings_sample": rag_64k_findings[:5],
        "scaling_curve": scaling_curve,
    }
    if tier_128k_payload is not None:
        result["tier_128k"] = tier_128k_payload
    return result
