"""Point-in-time SEC enforcement backtest.

For each pre-registered case (`data/backtest/cases.json`) we audit only the
filings filed before the issue became public, with the unchanged production
prompt, verify every quote, and score the result with a fixed rule. A peer
control run with the same cutoff and rule measures how often the topic
surfaces anyway.

Caveat that no protocol here removes: the model may know the later history
from pre-training. The cutoff guarantees the *evidence* predates the public
trigger (every quote is verified against a pre-cutoff filing); it cannot stop
prior knowledge from steering attention. The control runs bound that effect
from one side only.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable, Optional

from .analyzer import run_savant_audit
from .config import DATA_DIR, SUBQ_MODEL
from .context_metrics import annotate_audit
from .edgar import fetch_company_filings, load_corpus_text
from .verifier import verify_audit_report

BACKTEST_DIR = DATA_DIR / "backtest"
RUNS_DIR = BACKTEST_DIR / "runs"
CASES_PATH = BACKTEST_DIR / "cases.json"
RESULTS_PATH = BACKTEST_DIR / "results.json"


def load_cases(path: Path | None = None) -> list[dict[str, Any]]:
    return json.loads((path or CASES_PATH).read_text(encoding="utf-8"))["cases"]


def run_id(case: dict[str, Any], control: bool) -> str:
    return f"{case['id']}__{'CONTROL_' + case['control_ticker'] if control else case['ticker']}"


def run_case(
    case: dict[str, Any],
    control: bool = False,
    api_key: str | None = None,
    model: str = SUBQ_MODEL,
    progress_cb: Optional[Callable[[str], None]] = None,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Fetch point-in-time filings, run one blind Savant audit, verify, save."""
    log = progress_cb or (lambda _m: None)
    ticker = case["control_ticker"] if control else case["ticker"]
    rid = run_id(case, control)

    cik, company_name, docs = fetch_company_filings(
        ticker=ticker,
        years=case["years"],
        include_10q=case["q_filings"],
        progress_cb=log,
        write_manifest=False,
        filed_before=case["filed_before"],
    )
    if any(d.filing_date >= case["filed_before"] for d in docs):
        raise RuntimeError(f"{rid}: a filing on/after the cutoff leaked into the corpus")

    corpus_text, raw_map = load_corpus_text(docs, is_sector_audit=False)
    doc_meta_map = {d.doc_id: asdict(d) for d in docs}
    log(f"{rid}: {len(docs)} filings before {case['filed_before']}, sending one blind Savant request...")

    report, telemetry = run_savant_audit(
        company_name=company_name,
        ticker=ticker.upper(),
        corpus_text=corpus_text,
        api_key=api_key,
        model=model,
        has_proxies=False,
    )
    report = verify_audit_report(report, raw_map, doc_meta_map)

    payload: dict[str, Any] = {
        "run_id": rid,
        "case_id": case["id"],
        "is_control": control,
        "ticker": ticker.upper(),
        "company_name": company_name,
        "cik": cik,
        "is_sector_audit": False,
        "filed_before": case["filed_before"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "filings": [
            {
                "doc_id": d.doc_id,
                "ticker": d.ticker,
                "company_name": d.company_name,
                "form": d.form,
                "year": d.year,
                "filing_date": d.filing_date,
                "report_date": d.report_date,
                "sec_url": d.sec_url,
                "chars": d.chars,
                "est_tokens": d.est_tokens,
            }
            for d in docs
        ],
        "telemetry": telemetry,
        "report": report,
    }
    annotate_audit(payload)

    out_dir = runs_dir or RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{rid}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"{rid}: {telemetry.get('prompt_tokens', 0):,} prompt tokens, "
        f"{report['verification_stats']['verified_quotes']}/{report['verification_stats']['total_quotes']} quotes verified"
    )
    return payload


def _finding_text(f: dict[str, Any]) -> str:
    quotes = " ".join(e.get("quote", "") for e in f.get("evidence", []))
    return f"{f.get('title', '')} {f.get('summary', '')} {quotes}"


def score_run(payload: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered rule (scoring_version 1) to one saved run."""
    rx = re.compile(case["topic_regex"], re.IGNORECASE)
    start, end = case["violation_window"]
    filed = {f["doc_id"]: f["filing_date"] for f in payload.get("filings", [])}

    matches = []
    for f in payload.get("report", {}).get("findings", []):
        if not f.get("fully_verified"):
            continue
        if not rx.search(_finding_text(f)):
            continue
        in_window = [
            e["doc_id"] for e in f.get("evidence", []) if start <= filed.get(e.get("doc_id"), "") <= end
        ]
        if not in_window:
            continue
        matches.append({"finding_id": f["id"], "title": f.get("title", ""), "window_filings": sorted(set(in_window))})

    findings = payload.get("report", {}).get("findings", [])
    return {
        "run_id": payload["run_id"],
        "case_id": case["id"],
        "is_control": payload["is_control"],
        "ticker": payload["ticker"],
        "num_filings": len(payload.get("filings", [])),
        "latest_filing": max((f["filing_date"] for f in payload.get("filings", [])), default=""),
        "prompt_tokens": payload.get("telemetry", {}).get("prompt_tokens", 0),
        "findings": len(findings),
        "fully_verified_findings": sum(1 for f in findings if f.get("fully_verified")),
        "hit": bool(matches),
        "matches": matches,
    }


def score_all(runs_dir: Path | None = None, cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    base = runs_dir or RUNS_DIR
    rows = []
    for case in cases or load_cases():
        for control in (False, True):
            p = base / f"{run_id(case, control)}.json"
            if p.exists():
                rows.append(score_run(json.loads(p.read_text(encoding="utf-8")), case))
    cases_rows = [r for r in rows if not r["is_control"]]
    control_rows = [r for r in rows if r["is_control"]]
    return {
        "scoring_version": 1,
        "case_hits": sum(r["hit"] for r in cases_rows),
        "cases_run": len(cases_rows),
        "control_hits": sum(r["hit"] for r in control_rows),
        "controls_run": len(control_rows),
        "runs": rows,
    }


def write_results(results: dict[str, Any], path: Path | None = None) -> Path:
    out = path or RESULTS_PATH
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
