"""Deterministic long-context metrics for each finding.

For every verified evidence quote we know its character offset inside the
cleaned filing text. Because the Savant prompt is the filings concatenated in
manifest order (see `edgar.load_corpus_text`), we can place each quote at an
absolute position inside the packed corpus and measure how far apart the two
sides of a finding sit. No model is involved: everything here is arithmetic
over the showcase JSON.

A finding whose evidence spans more than a retrieval window (128K tokens) and
crosses companies or form types cannot be assembled by a single short-context
read; a finding whose evidence sits in two adjacent 10-Ks of one company
arguably can. We surface that difference instead of hiding it.
"""

from __future__ import annotations

from typing import Any

from .edgar import CHARS_PER_TOKEN, format_document_header

RAG_WINDOW_TOKENS = 128_000
LONG_RANGE_TOKENS = 500_000


def _doc_layout(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Absolute start (in chars) of each filing's body inside the packed corpus."""
    is_sector = bool(audit.get("is_sector_audit"))
    layout: dict[str, dict[str, Any]] = {}
    cursor = 0
    for idx, doc in enumerate(audit.get("filings", [])):
        meta = dict(doc)
        meta.setdefault("ticker", audit.get("ticker", ""))
        meta.setdefault("company_name", audit.get("company_name", ""))
        header = format_document_header(meta, is_sector_audit=is_sector)
        if idx > 0:
            cursor += 1  # "\n".join separator
        body_start = cursor + len(header)
        layout[doc["doc_id"]] = {
            "index": idx,
            "body_start": body_start,
            "form": doc.get("form", ""),
            "ticker": doc.get("ticker") or audit.get("ticker", ""),
        }
        cursor = body_start + int(doc.get("chars", 0))
    return layout


def finding_context_metrics(finding: dict[str, Any], layout: dict[str, dict[str, Any]]) -> dict[str, Any]:
    positions: list[int] = []
    filings: set[str] = set()
    forms: set[str] = set()
    tickers: set[str] = set()
    for ev in finding.get("evidence", []):
        doc = layout.get(ev.get("doc_id", ""))
        if not doc:
            continue
        filings.add(ev["doc_id"])
        forms.add(doc["form"])
        tickers.add((ev.get("ticker") or doc["ticker"] or "").upper())
        offset = ev.get("char_offset")
        if isinstance(offset, int) and offset >= 0:
            positions.append(doc["body_start"] + offset)

    span_tokens = int((max(positions) - min(positions)) / CHARS_PER_TOKEN) if len(positions) >= 2 else 0
    cross_company = len(tickers) >= 2
    cross_form = len(forms) >= 2
    exceeds_window = span_tokens > RAG_WINDOW_TOKENS

    if exceeds_window and (cross_company or cross_form or span_tokens >= LONG_RANGE_TOKENS):
        tier = "long_context"
    elif exceeds_window:
        tier = "cross_filing"
    else:
        tier = "local"

    return {
        "evidence_span_tokens": span_tokens,
        "distinct_filings": len(filings),
        "distinct_forms": sorted(forms),
        "distinct_tickers": sorted(t for t in tickers if t),
        "cross_company": cross_company,
        "cross_form": cross_form,
        "exceeds_128k_window": exceeds_window,
        "context_tier": tier,
    }


def annotate_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Attach `context_metrics` to every finding (in place) and return the audit."""
    layout = _doc_layout(audit)
    for finding in audit.get("report", {}).get("findings", []):
        finding["context_metrics"] = finding_context_metrics(finding, layout)
    return audit


def summarize(audit: dict[str, Any]) -> dict[str, Any]:
    findings = audit.get("report", {}).get("findings", [])
    tiers = [f.get("context_metrics", {}).get("context_tier") for f in findings]
    spans = sorted(f.get("context_metrics", {}).get("evidence_span_tokens", 0) for f in findings)
    median = spans[len(spans) // 2] if spans else 0
    return {
        "findings": len(findings),
        "long_context": tiers.count("long_context"),
        "cross_filing": tiers.count("cross_filing"),
        "local": tiers.count("local"),
        "median_span_tokens": median,
        "max_span_tokens": spans[-1] if spans else 0,
    }


def load_editorial(path: Any = None) -> dict[str, Any]:
    import json
    from pathlib import Path

    from .config import DATA_DIR

    p = Path(path) if path else DATA_DIR / "editorial.json"
    if not p.exists():
        return {"titles": {}, "external_validation": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def apply_editorial(audit: dict[str, Any], editorial: dict[str, Any]) -> dict[str, Any]:
    """Attach neutral `display_title` and `external_validation` without touching model output."""
    audit_id = audit.get("ticker", "")
    titles = editorial.get("titles", {}).get(audit_id, {})
    validations = editorial.get("external_validation", {}).get(audit_id, {})
    for finding in audit.get("report", {}).get("findings", []):
        fid = finding.get("id")
        finding.pop("display_title", None)
        finding.pop("external_validation", None)
        if fid in titles:
            finding["display_title"] = titles[fid]
        if fid in validations:
            finding["external_validation"] = validations[fid]
    return audit


def annotate_showcases(showcase_dir: Any = None) -> list[dict[str, Any]]:
    """Recompute context metrics and editorial layer for every saved showcase (idempotent)."""
    import json
    from pathlib import Path

    from .config import SHOWCASE_DIR

    base = Path(showcase_dir) if showcase_dir else SHOWCASE_DIR
    editorial = load_editorial()
    rows: list[dict[str, Any]] = []
    for p in sorted(base.glob("*.json")):
        if p.name.lower() == "index.json":
            continue
        audit = json.loads(p.read_text(encoding="utf-8"))
        annotate_audit(audit)
        apply_editorial(audit, editorial)
        audit["context_summary"] = summarize(audit)
        p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append({"audit": audit.get("ticker"), **audit["context_summary"]})
    return rows
