"""End-to-end FilingXRay pipeline: Single-Ticker & 3.5M-Token Multi-Company Sector Contagion Audits."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Optional

from .analyzer import (
    _normalize_finding_tickers,
    run_cached_followup,
    run_savant_audit,
    run_savant_contagion_audit,
)
from .config import FILINGS_DIR, SHOWCASE_DIR, SUBQ_MODEL
from .context_metrics import annotate_audit, apply_editorial, load_editorial, summarize
from .edgar import (
    CHARS_PER_TOKEN,
    FilingDoc,
    compute_period_label,
    ensure_local_corpus,
    fetch_company_filings,
    load_corpus_text,
)
from .rag_baseline import run_rag_64k_benchmark
from .snap_engine import compute_snap_inflections, run_snap_dual_analysis
from .verifier import verify_audit_report, verify_quote_in_text

DEFAULT_SAMPLE_QUESTIONS: dict[str, list[str]] = {
    "TSLA": [
        "Trace how Tesla's Full Self-Driving (FSD) and Robotaxi commercialization timelines and regulatory liability warnings shifted from 2016 through 2026.",
        "How did Tesla's off-balance-sheet purchase obligations, AI compute capex, and automotive gross margin / regulatory credit reliance evolve across recent 10-Ks and 10-Qs?",
    ],
    "NVDA": [
        "How did NVIDIA's customer concentration, sovereign/cloud purchase commitments, and U.S. China export-control revenue warnings escalate from 2018 through 2026?",
        "Trace NVIDIA's single-foundry TSMC dependency and inventory / supply-purchase obligation write-downs across its multi-year 10-K filings.",
    ],
    "AI_CONTAGION": [
        "Compare server and network equipment depreciation useful-life extensions across Microsoft, Meta, and Oracle against NVIDIA's annual GPU architecture cadence.",
        "Reconcile NVIDIA's disclosed customer revenue concentration with uncommenced finance leases and off-balance-sheet data-center commitments at Microsoft, Meta, and Oracle.",
    ],
    "TSLA_PROXIES": [
        "Cross-reference Elon Musk's DEF 14A proxy compensation milestones, share-pledging disclosures, and related-party SpaceX/xAI/X Corp transactions against Tesla's 10-K and 10-Q risk factors and footnotes.",
        "Compare how Tesla's DEF 14A proxy statements pitched FSD, Robotaxi, and vehicle growth targets to shareholders versus the actual liability hedges and delivery/margin realities in 10-K and 10-Q filings.",
    ],
    "BIGTECH_5": [
        "Compare antitrust, DOJ/EC enforcement, and AI regulatory exposure across Apple, Microsoft, Alphabet, Amazon, and Meta over the full 10-year filing history.",
        "Reconcile AI data-center capex surges, uncommenced lease obligations, and server depreciation useful-life changes across Microsoft, Alphabet, Amazon, Meta, and Apple.",
    ],
}


def verify_citations_list(
    citations: list[dict[str, Any]],
    raw_map: dict[str, str],
    doc_meta_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Programmatically verify every citation returned in a Q&A response against raw SEC text."""
    for c in citations:
        doc_id = str(c.get("doc_id", ""))
        quote = str(c.get("quote", ""))
        c_ticker = str(c.get("ticker", "")).strip().upper()

        raw_text = raw_map.get(doc_id, "")
        res = verify_quote_in_text(quote, raw_text)
        if not res["verified"]:
            ordered = sorted(
                raw_map.items(),
                key=lambda kv: (0 if (c_ticker and kv[0].startswith(c_ticker + "_")) else 1, kv[0]),
            )
            for alt_id, alt_text in ordered:
                if alt_id == doc_id:
                    continue
                alt_res = verify_quote_in_text(quote, alt_text)
                if alt_res["verified"]:
                    res = alt_res
                    doc_id = alt_id
                    c["doc_id"] = alt_id
                    break

        c["verified"] = res["verified"]
        c["match_type"] = res["match_type"]
        c["char_offset"] = res["char_offset"]
        c["matched_excerpt"] = res["matched_excerpt"]
        c["context_before"] = res["context_before"]
        c["context_after"] = res["context_after"]
        if doc_id in doc_meta_map:
            meta = doc_meta_map[doc_id]
            c["sec_url"] = meta.get("sec_url", "")
            c["filing_date"] = meta.get("filing_date", "")
            c["form"] = meta.get("form", "10-K")
            if meta.get("ticker"):
                c["ticker"] = meta["ticker"]
            if meta.get("period_label"):
                c["period_label"] = meta["period_label"]
    return citations


def write_showcase_index() -> Path:
    """Write `data/showcase/index.json` so static hosting (Vercel / GitHub Pages) works out of the box."""
    index_path = SHOWCASE_DIR / "index.json"
    audits = list_saved_audits()
    index_path.write_text(
        json.dumps({"audits": audits}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return index_path


def run_full_audit(
    ticker: str,
    years: int = 10,
    include_10q: int = 4,
    with_rag_benchmark: bool = True,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    progress_cb: Optional[Callable[[str], None]] = None,
    include_def14a: int = 0,
    audit_id: str | None = None,
    display_title: str | None = None,
    max_total_tokens: int = 3_650_000,
) -> dict[str, Any]:
    """Execute the complete single-company FilingXRay audit and persist under data/showcase/{AUDIT_ID}.json."""
    ticker_upper = ticker.strip().upper()
    out_id = (audit_id or ticker_upper).strip().upper()

    def log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    cik, company_name, docs = fetch_company_filings(
        ticker=ticker_upper,
        years=years,
        include_10q=include_10q,
        max_total_tokens=max_total_tokens,
        progress_cb=log,
        include_def14a=include_def14a,
        write_manifest=(out_id == ticker_upper),
    )
    effective_title = display_title or company_name
    has_proxies = any(d.form == "DEF 14A" for d in docs)

    total_chars = sum(d.chars for d in docs)
    total_est_tokens = sum(d.est_tokens for d in docs)
    log(
        f"Loaded {len(docs)} SEC filings ({docs[0].year}-{docs[-1].year}) | "
        f"{total_chars:,} chars (~{total_est_tokens:,} est. tokens). Packing 1-shot corpus..."
    )

    corpus_text, raw_map = load_corpus_text(docs, is_sector_audit=False)
    doc_meta_map = {d.doc_id: asdict(d) for d in docs}

    log(
        f"Sending ENTIRE {len(docs)}-filing corpus (~{total_est_tokens:,} tokens) to {model} in ONE request (zero RAG)..."
    )
    report, telemetry = run_savant_audit(
        company_name=effective_title,
        ticker=ticker_upper,
        corpus_text=corpus_text,
        api_key=api_key,
        model=model,
        has_proxies=has_proxies,
    )
    log(
        f"Savant responded in {telemetry['latency_seconds']}s | "
        f"{telemetry['prompt_tokens']:,} prompt tokens | "
        f"Est. cost: ${telemetry['estimated_cost_usd']:.4f}"
    )

    log("Programmatically verifying every cited quote against raw SEC EDGAR filings on disk...")
    report = verify_audit_report(report, raw_map, doc_meta_map)
    vstats = report["verification_stats"]
    log(
        f"Quote Verification: {vstats['verified_quotes']}/{vstats['total_quotes']} "
        f"({vstats['verification_rate_pct']}%) verified verbatim against raw SEC text."
    )

    rag_benchmark = None
    if with_rag_benchmark:
        log("Running reproducible 2-tier BM25 RAG scaling benchmark (64K + 128K Multi-Query RRF)...")
        rag_benchmark = run_rag_64k_benchmark(
            company_name=company_name,
            ticker=ticker_upper,
            docs=docs,
            raw_map=raw_map,
            savant_report=report,
            api_key=api_key,
            model=model,
            include_128k_tier=True,
            doc_meta_map=doc_meta_map,
            is_sector_audit=False,
            tickers=[ticker_upper],
            savant_prompt_tokens=telemetry.get("prompt_tokens"),
        )
        sc = rag_benchmark["scorecard"]
        sc128 = (rag_benchmark.get("tier_128k") or {}).get("scorecard", {})
        log(
            f"Scaling Curve: 64K RAG {sc['rag_caught_count']}/{sc['savant_findings_count']} ({sc['rag_recall_pct']}%) | "
            f"128K RRF RAG {sc128.get('rag_caught_count', 0)}/{sc['savant_findings_count']} ({sc128.get('rag_recall_pct', 0)}%) | "
            f"Savant Full-Context 100%."
        )

    filings_meta = [
        {
            "doc_id": d.doc_id,
            "ticker": d.ticker,
            "company_name": d.company_name,
            "period_label": d.period_label,
            "form": d.form,
            "year": d.year,
            "filing_date": d.filing_date,
            "report_date": d.report_date,
            "sec_url": d.sec_url,
            "chars": d.chars,
            "est_tokens": d.est_tokens,
        }
        for d in docs
    ]

    snap_analysis = run_snap_dual_analysis(
        filings_meta=filings_meta,
        raw_map=raw_map,
        findings=report.get("findings", []),
        api_key=api_key,
        progress_cb=log,
    )
    st = snap_analysis["telemetry"]
    log(
        f"Snap 1.3 completed {st['total_decisions']} structured decisions in {st['wall_seconds']}s "
        f"(avg finding gate: {st['avg_finding_gate_ms']}ms | output tokens: 0 | est. cost: ${st['estimated_cost_usd']:.4f})"
    )

    forms_breakdown = {
        "10-K": sum(1 for d in docs if d.form == "10-K"),
        "10-Q": sum(1 for d in docs if d.form == "10-Q"),
    }
    if has_proxies:
        forms_breakdown["DEF 14A"] = sum(1 for d in docs if d.form == "DEF 14A")

    payload = {
        "ticker": out_id,
        "company_name": effective_title,
        "cik": cik,
        "is_sector_audit": False,
        "tickers": [ticker_upper],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_stats": {
            "num_filings": len(docs),
            "year_start": docs[0].year,
            "year_end": docs[-1].year,
            "total_chars": total_chars,
            "est_tokens": total_est_tokens,
            "forms_breakdown": forms_breakdown,
        },
        "filings": filings_meta,
        "telemetry": telemetry,
        "report": report,
        "snap_analysis": snap_analysis,
        "rag_benchmark": rag_benchmark,
    }
    annotate_audit(payload)
    apply_editorial(payload, load_editorial())
    payload["context_summary"] = summarize(payload)

    out_path = SHOWCASE_DIR / f"{out_id}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_showcase_index()
    log(f"Saved audit report to {out_path}")
    return payload


def run_sector_contagion_audit(
    audit_id: str = "AI_CONTAGION",
    sector_name: str = "AI Infrastructure & Hyperscaler Capex Contagion",
    tickers: list[str] | None = None,
    years: int = 10,
    include_10q: int = 2,
    target_max_tokens: int = 3_650_000,
    with_rag_benchmark: bool = True,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Execute a ~3.5M-token multi-company sector contagion audit in ONE single Savant context window."""
    audit_upper = audit_id.strip().upper()
    clean_tickers = [
        t.strip().upper()
        for t in (tickers if tickers is not None else ["NVDA", "MSFT", "META", "ORCL"])
        if t.strip()
    ]
    if len(clean_tickers) < 2:
        raise ValueError("Sector contagion audit requires at least 2 tickers.")

    def log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    per_ticker_docs: dict[str, list[FilingDoc]] = {}
    company_names: dict[str, str] = {}
    ciks: dict[str, str] = {}

    for t in clean_tickers:
        cik, cname, t_docs = fetch_company_filings(
            ticker=t,
            years=years,
            include_10q=include_10q,
            max_total_tokens=target_max_tokens,
            progress_cb=log,
        )
        per_ticker_docs[t] = t_docs
        company_names[t] = cname
        ciks[t] = cik

    def _total_tokens() -> int:
        return sum(d.est_tokens for dlist in per_ticker_docs.values() for d in dlist)

    # Round-robin trim oldest filings ONLY if combined corpus exceeds target_max_tokens
    rr_idx = 0
    while _total_tokens() > target_max_tokens:
        droppable = [t for t in clean_tickers if len(per_ticker_docs[t]) > 3]
        if not droppable:
            break
        # Pick next ticker in round-robin order among those at or near max doc count
        max_len = max(len(per_ticker_docs[t]) for t in droppable)
        chosen = None
        for offset in range(len(clean_tickers)):
            cand = clean_tickers[(rr_idx + offset) % len(clean_tickers)]
            if cand in droppable and len(per_ticker_docs[cand]) >= max_len - 1:
                chosen = cand
                rr_idx = (rr_idx + offset + 1) % len(clean_tickers)
                break
        if chosen is None:
            chosen = droppable[0]
        dropped = per_ticker_docs[chosen].pop(0)
        log(
            f"Trimmed oldest filing {dropped.doc_id} (~{dropped.est_tokens:,} est. tokens) "
            f"to keep sector corpus <= {target_max_tokens:,} tokens."
        )

    all_docs: list[FilingDoc] = []
    for t in clean_tickers:
        all_docs.extend(per_ticker_docs[t])

    total_chars = sum(d.chars for d in all_docs)
    total_est_tokens = sum(d.est_tokens for d in all_docs)
    min_year = min(d.year for d in all_docs)
    max_year = max(d.year for d in all_docs)

    log(
        f"Packed {len(all_docs)} complete SEC filings across {len(clean_tickers)} companies "
        f"({', '.join(clean_tickers)} | {min_year}-{max_year}) -> "
        f"{total_chars:,} chars (~{total_est_tokens:,} est. tokens)."
    )

    corpus_text, raw_map = load_corpus_text(all_docs, is_sector_audit=True)
    doc_meta_map = {d.doc_id: asdict(d) for d in all_docs}

    log(
        f"Sending ENTIRE {len(all_docs)}-filing multi-company corpus (~{total_est_tokens:,} tokens) "
        f"to {model} in ONE single request (zero RAG)..."
    )
    report, telemetry = run_savant_contagion_audit(
        sector_name=sector_name,
        audit_id=audit_upper,
        tickers=clean_tickers,
        corpus_text=corpus_text,
        api_key=api_key,
        model=model,
    )
    log(
        f"Savant completed 1-shot sector contagion audit in {telemetry['latency_seconds']}s | "
        f"{telemetry['prompt_tokens']:,} prompt tokens | "
        f"Est. cost: ${telemetry['estimated_cost_usd']:.4f}"
    )

    log("Programmatically verifying every cross-company quote against raw SEC filings on disk...")
    report = verify_audit_report(report, raw_map, doc_meta_map)
    _normalize_finding_tickers(report)
    vstats = report["verification_stats"]
    cross_co_count = sum(
        1 for f in report.get("findings", []) if len(f.get("tickers_involved", [])) >= 2
    )
    log(
        f"Quote Verification: {vstats['verified_quotes']}/{vstats['total_quotes']} "
        f"({vstats['verification_rate_pct']}%) verified | "
        f"{cross_co_count}/{len(report.get('findings', []))} findings span >=2 companies."
    )

    rag_benchmark = None
    if with_rag_benchmark:
        log("Running 2-tier BM25 RAG scaling benchmark (64K Single-Query + 128K Multi-Query RRF)...")
        rag_benchmark = run_rag_64k_benchmark(
            company_name=sector_name,
            ticker=audit_upper,
            docs=all_docs,
            raw_map=raw_map,
            savant_report=report,
            api_key=api_key,
            model=model,
            include_128k_tier=True,
            doc_meta_map=doc_meta_map,
            is_sector_audit=True,
            tickers=clean_tickers,
            savant_prompt_tokens=telemetry.get("prompt_tokens"),
        )
        sc64 = rag_benchmark["scorecard"]
        sc128 = (rag_benchmark.get("tier_128k") or {}).get("scorecard", {})
        log(
            f"Context Scaling Curve: 64K RAG {sc64['rag_caught_count']}/{sc64['savant_findings_count']} ({sc64['rag_recall_pct']}%) | "
            f"128K RRF RAG {sc128.get('rag_caught_count', 0)}/{sc64['savant_findings_count']} ({sc128.get('rag_recall_pct', 0)}%) | "
            f"Savant {telemetry['prompt_tokens']:,}-tok Full-Context 100%."
        )

    filings_meta = [
        {
            "doc_id": d.doc_id,
            "ticker": d.ticker,
            "company_name": d.company_name,
            "period_label": d.period_label,
            "form": d.form,
            "year": d.year,
            "filing_date": d.filing_date,
            "report_date": d.report_date,
            "sec_url": d.sec_url,
            "chars": d.chars,
            "est_tokens": d.est_tokens,
        }
        for d in all_docs
    ]

    snap_analysis = run_snap_dual_analysis(
        filings_meta=filings_meta,
        raw_map=raw_map,
        findings=report.get("findings", []),
        api_key=api_key,
        progress_cb=log,
    )
    st = snap_analysis["telemetry"]
    log(
        f"Snap 1.3 completed {st['total_decisions']} structured decisions across {len(all_docs)} filings in {st['wall_seconds']}s "
        f"(output tokens: 0 | est. cost: ${st['estimated_cost_usd']:.4f})"
    )

    cohort_companies = [
        {
            "ticker": t,
            "company_name": company_names[t],
            "cik": ciks[t],
            "num_filings": len(per_ticker_docs[t]),
            "total_chars": sum(d.chars for d in per_ticker_docs[t]),
            "est_tokens": sum(d.est_tokens for d in per_ticker_docs[t]),
        }
        for t in clean_tickers
    ]

    payload = {
        "ticker": audit_upper,
        "company_name": sector_name,
        "cik": "MULTI_COHORT",
        "is_sector_audit": True,
        "tickers": clean_tickers,
        "cohort_companies": cohort_companies,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_stats": {
            "num_filings": len(all_docs),
            "num_companies": len(clean_tickers),
            "year_start": min_year,
            "year_end": max_year,
            "total_chars": total_chars,
            "est_tokens": total_est_tokens,
            "forms_breakdown": {
                "10-K": sum(1 for d in all_docs if d.form == "10-K"),
                "10-Q": sum(1 for d in all_docs if d.form == "10-Q"),
            },
        },
        "filings": filings_meta,
        "telemetry": telemetry,
        "report": report,
        "snap_analysis": snap_analysis,
        "rag_benchmark": rag_benchmark,
    }
    annotate_audit(payload)
    apply_editorial(payload, load_editorial())
    payload["context_summary"] = summarize(payload)

    out_path = SHOWCASE_DIR / f"{audit_upper}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_showcase_index()
    log(f"Saved sector contagion audit report to {out_path}")
    return payload


def enrich_audit_with_snap(
    ticker: str,
    api_key: str | None = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Attach SubQ Snap 1.3 decade risk heatmap & finding materiality scores to an existing saved audit."""
    ticker_upper = ticker.strip().upper()
    out_path = SHOWCASE_DIR / f"{ticker_upper}.json"
    if not out_path.exists():
        raise FileNotFoundError(f"No saved audit at {out_path}")

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    _, raw_map, doc_meta_map = ensure_local_corpus(
        ticker_upper, showcase_payload=payload, progress_cb=progress_cb
    )

    for fm in payload.get("filings", []):
        meta = doc_meta_map.get(fm["doc_id"], {})
        if meta.get("ticker"):
            fm["ticker"] = meta["ticker"]
        if meta.get("period_label"):
            fm["period_label"] = meta["period_label"]

    snap_analysis = run_snap_dual_analysis(
        filings_meta=payload.get("filings", []),
        raw_map=raw_map,
        findings=payload.get("report", {}).get("findings", []),
        api_key=api_key,
        progress_cb=progress_cb,
    )
    payload["snap_analysis"] = snap_analysis
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_showcase_index()
    return payload


def reverify_and_refresh_showcase(
    audit_id: str,
    reclean_edgar: bool = True,
    run_128k_rag: bool = False,
    generate_sample_qa: bool = False,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Re-clean SEC HTML, re-verify all quotes to exact character offsets, optionally run 128K RAG & sample Q&A."""
    audit_upper = audit_id.strip().upper()
    out_path = SHOWCASE_DIR / f"{audit_upper}.json"
    if not out_path.exists():
        raise FileNotFoundError(f"No saved showcase at {out_path}")

    def log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    is_sector = bool(payload.get("is_sector_audit", False))
    tickers_list = payload.get("tickers") or [audit_upper]
    payload["is_sector_audit"] = is_sector
    payload["tickers"] = tickers_list

    corpus_text, raw_map, doc_meta_map = ensure_local_corpus(
        audit_upper,
        showcase_payload=payload,
        progress_cb=log,
        force_reclean=reclean_edgar,
    )

    # Refresh filing metadata (period labels, tickers, cleaned char counts & calibrated token estimates)
    for fm in payload.get("filings", []):
        meta = doc_meta_map.get(fm["doc_id"], {})
        fm["ticker"] = meta.get("ticker", fm.get("ticker", audit_upper))
        fm["company_name"] = meta.get("company_name", fm.get("company_name", payload["company_name"]))
        fm["period_label"] = meta.get("period_label") or compute_period_label(
            fm.get("form", "10-K"),
            fm.get("filing_date", ""),
            fm.get("report_date", ""),
            int(fm["year"]),
        )
        fm["chars"] = meta.get("chars", fm.get("chars", 0))
        fm["est_tokens"] = meta.get("est_tokens", int(fm["chars"] / CHARS_PER_TOKEN))

    total_chars = sum(fm.get("chars", 0) for fm in payload.get("filings", []))
    total_est_tokens = sum(fm.get("est_tokens", 0) for fm in payload.get("filings", []))
    if "corpus_stats" in payload:
        payload["corpus_stats"]["total_chars"] = total_chars
        payload["corpus_stats"]["est_tokens"] = total_est_tokens

    # Sync single-company manifest.json on disk if present
    manifest_path = FILINGS_DIR / audit_upper / "manifest.json"
    if not is_sector and manifest_path.exists():
        manifest_docs = [
            FilingDoc(
                doc_id=fm["doc_id"],
                ticker=fm["ticker"],
                company_name=fm["company_name"],
                cik=str(payload.get("cik", "")),
                form=fm["form"],
                filing_date=fm["filing_date"],
                report_date=fm.get("report_date") or fm["filing_date"],
                year=int(fm["year"]),
                accession_number=doc_meta_map[fm["doc_id"]].get("accession_number", ""),
                primary_document=doc_meta_map[fm["doc_id"]].get(
                    "primary_document", fm["sec_url"].rsplit("/", 1)[-1]
                ),
                sec_url=fm["sec_url"],
                text_path=doc_meta_map[fm["doc_id"]]["text_path"],
                chars=fm["chars"],
                est_tokens=fm["est_tokens"],
                period_label=fm["period_label"],
            )
            for fm in payload.get("filings", [])
        ]
        manifest_path.write_text(
            json.dumps(
                {
                    "ticker": audit_upper,
                    "cik": payload.get("cik", ""),
                    "company_name": payload["company_name"],
                    "filings": [asdict(d) for d in manifest_docs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Re-verify every finding quote with exact O(N) character offsets & strict numeric checks
    log(f"Re-verifying all quotes in {audit_upper} against cleaned SEC EDGAR texts...")
    payload["report"] = verify_audit_report(payload["report"], raw_map, doc_meta_map)
    _normalize_finding_tickers(payload["report"], default_ticker=None if is_sector else audit_upper)
    vs = payload["report"]["verification_stats"]
    log(
        f"Verification: {vs['verified_quotes']}/{vs['total_quotes']} ({vs['verification_rate_pct']}%) | "
        f"Exact/Normalized: {vs['exact_or_normalized_quotes']}/{vs['total_quotes']}."
    )

    # Upgrade existing Snap matrix rows with ticker, period_label, and per_ticker_inflections
    if payload.get("snap_analysis"):
        snap = payload["snap_analysis"]
        for row in snap.get("filing_matrix", []):
            meta = doc_meta_map.get(row.get("doc_id", ""), {})
            row["ticker"] = meta.get("ticker") or row.get("ticker") or (
                row["doc_id"].split("_", 1)[0] if "_" in row.get("doc_id", "") else audit_upper
            )
            row["period_label"] = meta.get("period_label") or compute_period_label(
                row.get("form", "10-K"),
                row.get("filing_date", ""),
                meta.get("report_date", ""),
                int(row["year"]),
            )
        inflections, per_ticker = compute_snap_inflections(snap.get("filing_matrix", []))
        snap["inflections"] = inflections
        snap["per_ticker_inflections"] = per_ticker

    # Upgrade or backfill 2-tier RAG scaling curve
    if run_128k_rag:
        log("Running full 2-tier BM25 RAG scaling curve (64K Single-Query + 128K Multi-Query RRF)...")
        docs_for_rag = [
            FilingDoc(
                doc_id=fm["doc_id"],
                ticker=fm["ticker"],
                company_name=fm["company_name"],
                cik=str(payload.get("cik", "")),
                form=fm["form"],
                filing_date=fm["filing_date"],
                report_date=fm.get("report_date") or fm["filing_date"],
                year=int(fm["year"]),
                accession_number="",
                primary_document=fm["sec_url"].rsplit("/", 1)[-1],
                sec_url=fm["sec_url"],
                text_path=doc_meta_map[fm["doc_id"]]["text_path"],
                chars=fm["chars"],
                est_tokens=fm["est_tokens"],
                period_label=fm["period_label"],
            )
            for fm in payload.get("filings", [])
        ]
        payload["rag_benchmark"] = run_rag_64k_benchmark(
            company_name=payload["company_name"],
            ticker=audit_upper,
            docs=docs_for_rag,
            raw_map=raw_map,
            savant_report=payload["report"],
            api_key=api_key,
            model=model,
            include_128k_tier=True,
            doc_meta_map=doc_meta_map,
            is_sector_audit=is_sector,
            tickers=tickers_list,
            savant_prompt_tokens=payload.get("telemetry", {}).get("prompt_tokens"),
        )
    elif payload.get("rag_benchmark"):
        rb = payload["rag_benchmark"]
        if rb.get("rag_findings_sample"):
            verified_sample = verify_audit_report(
                {"findings": rb["rag_findings_sample"]}, raw_map, doc_meta_map
            )
            rb["rag_findings_sample"] = verified_sample["findings"]
            sample_vpct = verified_sample["verification_stats"]["verification_rate_pct"]
        else:
            sample_vpct = 0.0
        if "scaling_curve" not in rb:
            sc = rb.get("scorecard", {})
            rm = rb.get("rag_meta", {})
            rt = rb.get("rag_telemetry", {})
            tot = sc.get("savant_findings_count", len(payload["report"].get("findings", [])))
            rb["scaling_curve"] = [
                {
                    "tier_id": "rag_64k_single",
                    "label": "64K Single-Query BM25 RAG",
                    "prompt_tokens": rt.get("prompt_tokens") or rm.get("est_rag_tokens", 64000),
                    "caught_count": sc.get("rag_caught_count", 0),
                    "total_findings": tot,
                    "recall_pct": sc.get("rag_recall_pct", 0.0),
                    "verified_quotes_pct": sc.get("rag_verified_quotes_pct", sample_vpct),
                    "chunks_retrieved": rm.get("chunks_retrieved", 0),
                },
                {
                    "tier_id": "savant_full_context",
                    "label": "Savant 1-Shot Full Context (Zero RAG)",
                    "prompt_tokens": payload.get("telemetry", {}).get("prompt_tokens", total_est_tokens),
                    "caught_count": tot,
                    "total_findings": tot,
                    "recall_pct": 100.0 if tot else 0.0,
                    "verified_quotes_pct": vs["verification_rate_pct"],
                    "chunks_retrieved": 0,
                },
            ]

    if generate_sample_qa:
        questions = DEFAULT_SAMPLE_QUESTIONS.get(audit_upper)
        if not questions:
            top_topics = [f.get("title", "") for f in payload["report"].get("findings", [])[:2]]
            questions = [
                f"Provide verbatim cross-year SEC filing evidence explaining: {t}"
                for t in top_topics
                if t
            ]
        sample_qa: list[dict[str, Any]] = []
        for q_idx, q_text in enumerate(questions, 1):
            log(f"Generating & verifying cached follow-up Q&A [{q_idx}/{len(questions)}] for {audit_upper}...")
            parsed, qa_tel = run_cached_followup(
                company_name=payload["company_name"],
                ticker=audit_upper,
                corpus_text=corpus_text,
                question=q_text,
                api_key=api_key,
                model=model,
                is_sector_audit=is_sector,
                tickers=tickers_list,
            )
            citations = verify_citations_list(
                parsed.get("citations", []), raw_map, doc_meta_map
            )
            sample_qa.append(
                {
                    "question": q_text,
                    "answer": parsed.get("answer", ""),
                    "citations": citations,
                    "telemetry": qa_tel,
                }
            )
        payload["sample_qa"] = sample_qa

    annotate_audit(payload)
    apply_editorial(payload, load_editorial())
    payload["context_summary"] = summarize(payload)

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_showcase_index()
    log(f"Refreshed showcase saved to {out_path}")
    return payload


def load_saved_audit(ticker: str) -> dict[str, Any] | None:
    p = SHOWCASE_DIR / f"{ticker.strip().upper()}.json"
    if not p.exists() or p.name.lower() == "index.json":
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def list_saved_audits() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in sorted(SHOWCASE_DIR.glob("*.json")):
        if p.name.lower() == "index.json":
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            is_sector = bool(d.get("is_sector_audit", False))
            tickers_list = d.get("tickers") or ([d["ticker"]] if d.get("ticker") else [])
            snap_decisions = (
                (d.get("snap_analysis") or {})
                .get("telemetry", {})
                .get("total_decisions", 0)
            )
            rag_bench = d.get("rag_benchmark") or {}
            items.append(
                {
                    "ticker": d["ticker"],
                    "company_name": d["company_name"],
                    "is_sector_audit": is_sector,
                    "tickers": tickers_list,
                    "generated_at": d.get("generated_at", ""),
                    "prompt_tokens": d.get("telemetry", {}).get("prompt_tokens", 0),
                    "num_filings": d.get("corpus_stats", {}).get("num_filings", 0),
                    "year_start": d.get("corpus_stats", {}).get("year_start", ""),
                    "year_end": d.get("corpus_stats", {}).get("year_end", ""),
                    "findings_count": len(d.get("report", {}).get("findings", [])),
                    "verification_rate_pct": d.get("report", {})
                    .get("verification_stats", {})
                    .get("verification_rate_pct", 0),
                    "rag_recall_pct": rag_bench.get("scorecard", {}).get("rag_recall_pct", None),
                    "rag_128k_recall_pct": (rag_bench.get("tier_128k") or {})
                    .get("scorecard", {})
                    .get("rag_recall_pct", None),
                    "snap_decisions": snap_decisions,
                    "context_summary": d.get("context_summary"),
                }
            )
        except Exception:
            continue

    # Order multi-million-token sector & full-stack proxy showcases FIRST by descending token scale
    items.sort(
        key=lambda x: (
            0 if (x["is_sector_audit"] or int(x.get("prompt_tokens") or 0) >= 1_500_000) else 1,
            -int(x.get("prompt_tokens") or 0),
            str(x["ticker"]),
        )
    )
    return items
