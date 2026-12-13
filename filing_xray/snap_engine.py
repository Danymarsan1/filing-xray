"""SubQ Snap 1.3 (System 1) probabilistic risk telemetry & independent finding verification engine.

Uses POST https://api.subq.ai/v1/systemone with all 3 Snap 1.3 primitives:
- `score`: continuous probability-weighted risk intensity (0.0 - 4.0) across every full SEC filing
- `noul`: calibrated probability (0.0 - 1.0) of contradiction / tone deterioration
- `choice`: structured institutional desk routing (equity_research, legal_regulatory, governance_proxy, credit_accounting)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional

import httpx

from .config import SUBQ_API_KEY, SUBQ_BASE_URL
from .edgar import compute_period_label

SNAP_MODEL = "subq-snap-1.3"
SNAP_ENDPOINT = f"{SUBQ_BASE_URL.rstrip('/')}/systemone"
SNAP_PRICE_INPUT_PER_1M = 0.04  # Output is free ($0) on Snap 1.3

# Max chars per filing sent to Snap 1.3 (384K token limit -> 900K chars is safely ~190K-240K tokens)
SNAP_MAX_CHARS = 900_000

FILING_RISK_QUESTIONS: dict[str, dict[str, Any]] = {
    "regulatory_litigation": {
        "type": "score",
        "instructions": "Rate the severity of regulatory scrutiny, government investigations, and material litigation risk disclosed in this SEC filing.",
        "criteria": [
            "Routine boilerplate only",
            "Minor isolated inquiries",
            "Active multi-agency scrutiny or material lawsuits",
            "High-impact enforcement or class-action exposure",
            "Severe existential regulatory or legal threat",
        ],
    },
    "product_liability_tech": {
        "type": "score",
        "instructions": "Rate the level of product liability, safety, or core technology execution risk disclosed in this filing.",
        "criteria": [
            "Minimal standard product risk",
            "Moderate rollout or quality caveats",
            "Significant safety, recall, or execution risk",
            "Heavy liability disclaimers around core flagship products",
            "Severe unresolved safety or technology failure risk",
        ],
    },
    "governance_key_person": {
        "type": "score",
        "instructions": "Rate corporate governance, related-party transaction, executive compensation, and key-person dependency risk in this filing.",
        "criteria": [
            "Standard institutional governance",
            "Mild key-person dependency",
            "Notable CEO concentration or related-party ties",
            "Contested compensation, dual-role, or major related-party risk",
            "Acute governance and key-person concentration risk",
        ],
    },
    "supply_geopolitical": {
        "type": "score",
        "instructions": "Rate supply-chain bottleneck, tariff, export-control, and geopolitical/geographic concentration risk in this filing.",
        "criteria": [
            "Diversified low-friction supply chain",
            "Routine supplier or currency caveats",
            "Meaningful single-region or supplier reliance",
            "Major tariff, export-control, or geopolitical exposure",
            "Critical cross-border supply or market-access threat",
        ],
    },
    "margin_capital_pressure": {
        "type": "score",
        "instructions": "Rate margin compression, cash-burn, capex strain, or earnings-quality reliance (e.g. non-core credits) disclosed in this filing.",
        "criteria": [
            "Strong resilient margins and cash flow",
            "Mild cyclical margin or capex pressure",
            "Visible margin compression or heavy capex commitments",
            "Significant earnings reliance on volatile or non-core items",
            "Severe financial or liquidity stress",
        ],
    },
    "accounting_off_balance": {
        "type": "score",
        "instructions": "Rate exposure to accounting estimate revisions, residual value guarantees, warranty reserves, or off-balance-sheet commitments.",
        "criteria": [
            "Conservative standard accounting",
            "Modest warranty or reserve estimates",
            "Growing guarantees, deferred revenue, or estimate sensitivity",
            "Large multi-billion guarantee or reserve exposure",
            "Critical accounting or off-balance-sheet liability risk",
        ],
    },
    "defensive_disclosure_tone": {
        "type": "noul",
        "instructions": "Does this filing exhibit unusually defensive, cautious, or newly escalated risk-factor language compared to standard boilerplate?",
        "criteria": {
            "true": "Specific newly escalated warnings, investigations, or liability hedges",
            "false": "Mostly routine standard corporate risk disclosures",
        },
    },
}

RISK_DIMENSION_LABELS = {
    "regulatory_litigation": "Regulatory & litigation",
    "product_liability_tech": "Product & tech execution",
    "governance_key_person": "Governance & key-person",
    "supply_geopolitical": "Supply & geopolitical",
    "margin_capital_pressure": "Margins & earnings quality",
    "accounting_off_balance": "Guarantees & accounting",
}


def _call_snap(
    state: Any,
    questions: dict[str, Any],
    api_key: str | None = None,
    model: str = SNAP_MODEL,
) -> tuple[dict[str, Any], float]:
    key = api_key or SUBQ_API_KEY
    if not key:
        raise ValueError("SUBQ_API_KEY is not set.")

    t0 = time.perf_counter()
    data: dict[str, Any] = {}
    for attempt in range(2):
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    SNAP_ENDPOINT,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "state": state,
                        "questions": questions,
                    },
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(1.5)
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            is_retryable = isinstance(exc, httpx.TransportError) or (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code in (429, 500, 502, 503, 504)
            )
            if attempt == 0 and is_retryable:
                time.sleep(1.5)
                continue
            raise

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return data, latency_ms


def _row_ticker(doc_meta: dict[str, Any]) -> str:
    if doc_meta.get("ticker"):
        return str(doc_meta["ticker"]).strip().upper()
    doc_id = str(doc_meta.get("doc_id", ""))
    if "_" in doc_id:
        return doc_id.split("_", 1)[0].strip().upper()
    return ""


def score_filing_with_snap(
    doc_meta: dict[str, Any],
    raw_text: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run 7 simultaneous structured Snap 1.3 decisions on one complete SEC filing."""
    clipped = raw_text[:SNAP_MAX_CHARS]
    data, latency_ms = _call_snap(
        state=clipped,
        questions=FILING_RISK_QUESTIONS,
        api_key=api_key,
    )
    answers = data.get("answers", {})
    usage = data.get("usage", {})

    scores = {}
    for k in RISK_DIMENSION_LABELS:
        ans = answers.get(k, {})
        scores[k] = round(float(ans.get("score", 0.0)), 2)

    tone_prob = round(float(answers.get("defensive_disclosure_tone", {}).get("noul", 0.0)), 3)
    composite_risk = round(sum(scores.values()) / max(1, len(scores)), 2)

    year = int(doc_meta["year"])
    form = str(doc_meta.get("form", "10-K"))
    fdate = str(doc_meta.get("filing_date", ""))
    rdate = str(doc_meta.get("report_date") or fdate)
    period_label = doc_meta.get("period_label") or compute_period_label(form, fdate, rdate, year)

    return {
        "doc_id": doc_meta["doc_id"],
        "ticker": _row_ticker(doc_meta),
        "period_label": period_label,
        "year": year,
        "form": form,
        "filing_date": fdate,
        "scores": scores,
        "defensive_tone_prob": tone_prob,
        "composite_risk": composite_risk,
        "input_tokens": int(usage.get("input_tokens", 0)),
        "latency_ms": latency_ms,
    }


def score_finding_with_snap(
    finding: dict[str, Any],
    api_key: str | None = None,
) -> dict[str, Any]:
    """System 1 independent verification: score materiality, contradiction probability, and desk routing."""
    evidence_text = "\n\n".join(
        f"[{ev.get('ticker', '') + ' ' if ev.get('ticker') else ''}{ev.get('year')} | "
        f"{ev.get('doc_id')} | {ev.get('section', '')}]\n"
        f"Quote: \"{ev.get('quote', '')}\"\n"
        f"Note: {ev.get('interpretation', '')}"
        for ev in finding.get("evidence", [])
    )
    tickers_involved = ", ".join(finding.get("tickers_involved", []) or [])
    cohort_line = f"Companies Involved: {tickers_involved}\n" if tickers_involved else ""
    state = (
        f"Finding {finding.get('id')}: {finding.get('title')}\n"
        f"Category: {finding.get('category')} | Span: {finding.get('timeline_span')}\n"
        f"{cohort_line}"
        f"Summary: {finding.get('summary')}\n\n"
        f"Verbatim SEC Evidence:\n{evidence_text}"
    )

    questions = {
        "contradiction_confidence": {
            "type": "noul",
            "instructions": "Do the verbatim SEC quotes above establish a genuine, substantive cross-year or cross-company contradiction, silent risk shift, timeline slip, or material exposure change?",
            "criteria": {
                "true": "Clear, verifiable substantive shift, asymmetry, or contradiction backed by the quotes",
                "false": "Weak, overstated, or merely cosmetic wording change",
            },
        },
        "investor_materiality": {
            "type": "score",
            "instructions": "Rate the financial or legal materiality of this disclosure shift or contagion exposure for institutional investors.",
            "criteria": [
                "Trivial / cosmetic wording",
                "Low — minor context",
                "Moderate — worth analyst tracking",
                "High — impacts valuation, margin, or legal risk",
                "Critical — market-moving governance, financial, or liability exposure",
            ],
        },
        "desk_routing": {
            "type": "choice",
            "instructions": "Which institutional research desk should own follow-up on this finding?",
            "criteria": {
                "equity_research": "Revenue, margins, product timelines, or competitive positioning",
                "legal_regulatory": "Litigation, regulatory investigations, safety, or product liability",
                "governance_proxy": "Executive pay, CEO key-person risk, board, or related-party deals",
                "credit_accounting": "Off-balance-sheet guarantees, leases, reserves, debt, or accounting estimates",
            },
        },
    }

    data, latency_ms = _call_snap(state=state, questions=questions, api_key=api_key)
    answers = data.get("answers", {})
    usage = data.get("usage", {})

    conf = round(float(answers.get("contradiction_confidence", {}).get("noul", 0.0)), 3)
    mat = round(float(answers.get("investor_materiality", {}).get("score", 0.0)), 2)
    desk = str(answers.get("desk_routing", {}).get("choice", "equity_research"))

    return {
        "finding_id": finding.get("id"),
        "contradiction_confidence": conf,
        "investor_materiality": mat,
        "desk_routing": desk,
        "input_tokens": int(usage.get("input_tokens", 0)),
        "latency_ms": latency_ms,
    }


def _compute_single_series_inflections(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(rows) < 2:
        return []
    ordered = sorted(rows, key=lambda r: (str(r.get("filing_date", "")), int(r.get("year", 0))))
    first_r, last_r = ordered[0], ordered[-1]
    inflections: list[dict[str, Any]] = []
    for dim_key, dim_label in RISK_DIMENSION_LABELS.items():
        s0 = round(float(first_r["scores"][dim_key]), 2)
        s1 = round(float(last_r["scores"][dim_key]), 2)
        delta = round(s1 - s0, 2)
        peak_row = max(ordered, key=lambda r: float(r["scores"][dim_key]))
        inflections.append(
            {
                "dimension": dim_key,
                "label": dim_label,
                "start_score": s0,
                "end_score": s1,
                "delta": delta,
                "peak_year": peak_row["year"],
                "peak_score": round(float(peak_row["scores"][dim_key]), 2),
            }
        )
    inflections.sort(key=lambda x: abs(x["delta"]), reverse=True)
    return inflections


def compute_snap_inflections(
    filing_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Compute decade risk inflections safely for both single-company and multi-company cohorts.

    When multiple tickers are present, never cross-subtracts Company A's earliest filing from Company B's latest filing:
    instead computes each company's own trajectory in `per_ticker_inflections` and averages earliest-period vs
    latest-period scores across paired cohort companies for overall `inflections`.
    """
    if len(filing_rows) < 2:
        return [], {}

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in filing_rows:
        t = _row_ticker(r)
        grouped.setdefault(t, []).append(r)

    non_empty_tickers = [t for t in grouped if t]
    if len(non_empty_tickers) <= 1:
        inflections = _compute_single_series_inflections(filing_rows)
        per_ticker = {non_empty_tickers[0]: inflections} if (non_empty_tickers and inflections) else {}
        return inflections, per_ticker

    per_ticker_inflections: dict[str, list[dict[str, Any]]] = {}
    paired_series: list[list[dict[str, Any]]] = []
    for t in non_empty_tickers:
        t_rows = sorted(
            grouped[t],
            key=lambda r: (str(r.get("filing_date", "")), int(r.get("year", 0))),
        )
        if len(t_rows) >= 2:
            per_ticker_inflections[t] = _compute_single_series_inflections(t_rows)
            paired_series.append(t_rows)

    if not paired_series:
        return [], per_ticker_inflections

    n_companies = len(paired_series)
    cohort_inflections: list[dict[str, Any]] = []
    for dim_key, dim_label in RISK_DIMENSION_LABELS.items():
        start_avg = round(
            sum(float(series[0]["scores"][dim_key]) for series in paired_series) / n_companies, 2
        )
        end_avg = round(
            sum(float(series[-1]["scores"][dim_key]) for series in paired_series) / n_companies, 2
        )
        delta = round(end_avg - start_avg, 2)
        peak_row = max(filing_rows, key=lambda r: float(r["scores"][dim_key]))
        cohort_inflections.append(
            {
                "dimension": dim_key,
                "label": dim_label,
                "start_score": start_avg,
                "end_score": end_avg,
                "delta": delta,
                "peak_year": peak_row["year"],
                "peak_score": round(float(peak_row["scores"][dim_key]), 2),
                "peak_ticker": _row_ticker(peak_row),
            }
        )
    cohort_inflections.sort(key=lambda x: abs(x["delta"]), reverse=True)
    return cohort_inflections, per_ticker_inflections


def run_snap_dual_analysis(
    filings_meta: list[dict[str, Any]],
    raw_map: dict[str, str],
    findings: list[dict[str, Any]],
    api_key: str | None = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Run SubQ Snap 1.3 across all full SEC filings (heatmap) + all Savant findings (verification gate)."""
    t0 = time.perf_counter()

    if progress_cb:
        progress_cb(
            f"Running SubQ Snap 1.3 (System 1) across {len(filings_meta)} complete SEC filings "
            f"({len(filings_meta) * len(FILING_RISK_QUESTIONS)} probabilistic judgments)..."
        )

    filing_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(score_filing_with_snap, fm, raw_map[fm["doc_id"]], api_key): fm["doc_id"]
            for fm in filings_meta
            if fm["doc_id"] in raw_map
        }
        for fut in as_completed(futs):
            filing_rows.append(fut.result())

    # Sort matching filings_meta order
    order = {fm["doc_id"]: i for i, fm in enumerate(filings_meta)}
    filing_rows.sort(key=lambda r: order.get(r["doc_id"], 9999))

    if progress_cb:
        progress_cb(
            f"Running SubQ Snap 1.3 independent materiality & desk-routing gate on {len(findings)} Savant findings..."
        )

    finding_scores: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(score_finding_with_snap, f, api_key): f.get("id") for f in findings}
        for fut in as_completed(futs):
            res = fut.result()
            finding_scores[res["finding_id"]] = res

    # Attach Snap 1.3 verification directly onto each finding
    for f in findings:
        snap_res = finding_scores.get(f.get("id"))
        if snap_res:
            f["snap_verification"] = snap_res

    total_wall_s = round(time.perf_counter() - t0, 2)
    total_input_tokens = sum(r["input_tokens"] for r in filing_rows) + sum(
        s["input_tokens"] for s in finding_scores.values()
    )
    total_decisions = len(filing_rows) * len(FILING_RISK_QUESTIONS) + len(finding_scores) * 3
    avg_finding_latency_ms = round(
        sum(s["latency_ms"] for s in finding_scores.values()) / max(1, len(finding_scores)), 1
    )
    est_cost_usd = round((total_input_tokens / 1_000_000) * SNAP_PRICE_INPUT_PER_1M, 4)

    inflections, per_ticker_inflections = compute_snap_inflections(filing_rows)

    result: dict[str, Any] = {
        "model": SNAP_MODEL,
        "dimensions": RISK_DIMENSION_LABELS,
        "filing_matrix": filing_rows,
        "inflections": inflections,
        "per_ticker_inflections": per_ticker_inflections,
        "telemetry": {
            "total_decisions": total_decisions,
            "total_input_tokens": total_input_tokens,
            "output_tokens": 0,
            "wall_seconds": total_wall_s,
            "avg_finding_gate_ms": avg_finding_latency_ms,
            "estimated_cost_usd": est_cost_usd,
        },
    }
    return result
