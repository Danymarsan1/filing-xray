"""Comprehensive unit tests for FilingXRay forensic engine, verifier, Snap cohort math, RAG RRF, and FastAPI."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import pytest

from filing_xray.analyzer import (
    FORENSIC_CONTAGION_SYSTEM_PROMPT,
    FORENSIC_SYSTEM_PROMPT,
    build_contagion_audit_user_prompt,
    build_single_audit_user_prompt,
    run_cached_followup,
    stream_chat_completion,
)
from filing_xray.edgar import (
    CHARS_PER_TOKEN,
    FilingDoc,
    clean_sec_html,
    compute_period_label,
    ensure_local_corpus,
    load_corpus_text,
)
from filing_xray.rag_baseline import (
    RAG_128K_SUBQUERIES,
    build_rag_64k_context,
    build_rag_128k_multiquery_context,
)
from filing_xray.server import app
from filing_xray.snap_engine import RISK_DIMENSION_LABELS, compute_snap_inflections
from filing_xray.verifier import verify_audit_report, verify_quote_in_text


# ---------------------------------------------------------------------------
# 1. SEC EDGAR iXBRL Cleaner, Period Labels, Token Calibration & Corpus Parity
# ---------------------------------------------------------------------------


def test_chars_per_token_calibrated() -> None:
    assert CHARS_PER_TOKEN == pytest.approx(4.72)


def test_clean_sec_html_preserves_ixbrl_inline_numbers_and_fixes_spacing() -> None:
    raw_html = """
    <html>
      <head>
        <style>.hidden { color: red; }</style>
        <script>console.log("ignore");</script>
      </head>
      <body>
        <ix:header><ix:hidden><ix:nonFraction>999999</ix:nonFraction></ix:hidden></ix:header>
        <div style="display: none">Secret hidden XBRL taxonomy 888888</div>
        <p>Table of Contents</p>
        <p>--------------------</p>
        <p>Page 14</p>
        <p>- 14 -</p>
        <p>During fiscal 2025, we signed cloud agreements increasing commitments to $<span>390</span> billion.</p>
        <div>
          Total purchase obligations reached <span>$</span> <ix:nonFraction name="us-gaap:Commitments">95.2</ix:nonFraction>
          billion, representing less than <ix:nonFraction>1</ix:nonFraction> % of authorized backlog and
          <ix:nonFraction>8</ix:nonFraction> distinct data center regions.
        </div>
        <table>
          <tr><th>Metric</th><th>2024</th><th>2025</th></tr>
          <tr><td>Capex</td><td>$ 32.4</td><td>$ 58.9</td></tr>
        </table>
      </body>
    </html>
    """
    cleaned = clean_sec_html(raw_html)

    assert "999999" not in cleaned
    assert "888888" not in cleaned
    assert "Table of Contents" not in cleaned
    assert "Page 14" not in cleaned
    assert "- 14 -" not in cleaned
    assert "----" not in cleaned

    assert "increasing commitments to $390 billion." in cleaned
    assert "$95.2 billion" in cleaned
    assert "less than 1% of authorized backlog" in cleaned
    assert "8 distinct data center regions." in cleaned
    assert "Capex $32.4 $58.9" in cleaned


def test_compute_period_label_distinguishes_10k_and_10q_quarters() -> None:
    assert compute_period_label("10-K", "2026-01-29", "2025-12-31", 2025) == "FY2025"
    assert compute_period_label("10-Q", "2026-04-24", "2026-03-31", 2026) == "2026 Q1"
    assert compute_period_label("10-Q", "2026-07-23", "2026-06-30", 2026) == "2026 Q2"
    assert compute_period_label("10-Q", "2026-10-22", "2026-09-30", 2026) == "2026 Q3"
    assert compute_period_label("10-Q", "2027-01-15", "2026-12-27", 2026) == "2026 Q4"


def test_filing_doc_backward_compatible_with_legacy_manifest_dict() -> None:
    legacy_dict = {
        "doc_id": "TSLA_10-Q_2026-07-23",
        "ticker": "TSLA",
        "company_name": "Tesla, Inc.",
        "cik": "0001318605",
        "form": "10-Q",
        "filing_date": "2026-07-23",
        "report_date": "2026-06-30",
        "year": 2026,
        "accession_number": "0001628280-26-000001",
        "primary_document": "tsla-20260630.htm",
        "sec_url": "https://www.sec.gov/Archives/edgar/data/1318605/0001/tsla.htm",
        "text_path": "data/filings/TSLA/TSLA_10-Q_2026-07-23.txt",
        "chars": 120000,
        "est_tokens": 25423,
    }
    doc = FilingDoc(**legacy_dict)
    assert doc.period_label == "2026 Q2"


def test_load_corpus_and_ensure_local_corpus_produce_identical_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filing_xray.edgar.FILINGS_DIR", tmp_path)
    nvda_dir = tmp_path / "NVDA"
    msft_dir = tmp_path / "MSFT"
    nvda_dir.mkdir()
    msft_dir.mkdir()

    nvda_txt = nvda_dir / "NVDA_10-K_2025-02-26.txt"
    msft_txt = msft_dir / "MSFT_10-K_2025-07-30.txt"
    nvda_txt.write_text("NVIDIA filing body content " * 80, encoding="utf-8")
    msft_txt.write_text("Microsoft filing body content " * 80, encoding="utf-8")

    docs = [
        FilingDoc(
            doc_id="NVDA_10-K_2025-02-26",
            ticker="NVDA",
            company_name="NVIDIA CORP",
            cik="0001045810",
            form="10-K",
            filing_date="2025-02-26",
            report_date="2025-01-26",
            year=2025,
            accession_number="0001045810-25-000010",
            primary_document="nvda-20250126.htm",
            sec_url="https://www.sec.gov/nvda.htm",
            text_path=str(nvda_txt),
            chars=nvda_txt.stat().st_size,
            est_tokens=500,
        ),
        FilingDoc(
            doc_id="MSFT_10-K_2025-07-30",
            ticker="MSFT",
            company_name="MICROSOFT CORP",
            cik="0000789019",
            form="10-K",
            filing_date="2025-07-30",
            report_date="2025-06-30",
            year=2025,
            accession_number="0000950170-25-000020",
            primary_document="msft-20250630.htm",
            sec_url="https://www.sec.gov/msft.htm",
            text_path=str(msft_txt),
            chars=msft_txt.stat().st_size,
            est_tokens=500,
        ),
    ]

    corpus_from_docs, _ = load_corpus_text(docs, is_sector_audit=True)
    showcase_payload = {
        "ticker": "AI_CONTAGION",
        "company_name": "AI Contagion Cohort",
        "is_sector_audit": True,
        "tickers": ["NVDA", "MSFT"],
        "filings": [asdict(d) for d in docs],
    }
    corpus_from_ensure, _, meta_map = ensure_local_corpus(
        "AI_CONTAGION", showcase_payload=showcase_payload
    )
    assert corpus_from_docs == corpus_from_ensure
    assert "TICKER: NVDA | COMPANY: NVIDIA CORP" in corpus_from_ensure
    assert meta_map["NVDA_10-K_2025-02-26"]["period_label"] == "FY2025"


# ---------------------------------------------------------------------------
# 2. Verifier: Exact Character Offsets & Strict Numeric Anti-Hallucination
# ---------------------------------------------------------------------------


def test_verifier_returns_exact_char_offset_even_with_irregular_whitespace_and_toc() -> None:
    preamble = "HEADER BLOCK   \n\n\n" + ("Boilerplate intro paragraph.\n\n\n" * 60)
    target_in_raw = (
        "In   July 2022,   we completed an assessment of the useful lives\n"
        "47\nTable of Contents\n"
        "of our server and network equipment and extended the estimated useful life from four years to six years."
    )
    suffix = "\n\nSubsequent footnote disclosures follow here."
    raw_text = preamble + target_in_raw + suffix

    quote = (
        "In July 2022, we completed an assessment of the useful lives of our server and network equipment "
        "and extended the estimated useful life from four years to six years."
    )
    res = verify_quote_in_text(quote, raw_text)

    assert res["verified"] is True
    assert res["match_type"] == "normalized"
    assert res["char_offset"] == len(preamble)
    assert raw_text[res["char_offset"] :].startswith(res["matched_excerpt"])
    assert res["matched_excerpt"] == target_in_raw
    assert len(res["context_before"]) > 0
    assert len(res["context_after"]) > 0


def test_verifier_strictly_rejects_altered_trailing_dollar_amount() -> None:
    raw_text = (
        "Item 7. Liquidity and Capital Resources.\n"
        "During fiscal 2025, we entered into multi-year cloud infrastructure capacity agreements "
        "increasing our total non-cancelable purchase commitments to $390 billion over the next five years.\n"
        "We expect these obligations to be funded from operating cash flows."
    )

    # First 90+ characters match verbatim, AND trailing words match, ONLY $390 -> $999 was hallucinated!
    hallucinated_quote = (
        "During fiscal 2025, we entered into multi-year cloud infrastructure capacity agreements "
        "increasing our total non-cancelable purchase commitments to $999 billion over the next five years."
    )
    res_bad_num = verify_quote_in_text(hallucinated_quote, raw_text)
    assert res_bad_num["verified"] is False
    assert res_bad_num["char_offset"] == -1

    # Also reject if ellipsis is used with an altered number
    hallucinated_ellipsis = (
        "During fiscal 2025, we entered into multi-year cloud infrastructure capacity agreements ... "
        "to $999 billion over the next five years."
    )
    assert verify_quote_in_text(hallucinated_ellipsis, raw_text)["verified"] is False

    # Also reject if scale unit was altered ($390 billion -> $390 million)
    hallucinated_scale = (
        "During fiscal 2025, we entered into multi-year cloud infrastructure capacity agreements "
        "increasing our total non-cancelable purchase commitments to $390 million over the next five years."
    )
    assert verify_quote_in_text(hallucinated_scale, raw_text)["verified"] is False

    # Genuine verbatim quote verifies cleanly with exact char_offset
    valid_quote = (
        "During fiscal 2025, we entered into multi-year cloud infrastructure capacity agreements "
        "increasing our total non-cancelable purchase commitments to $390 billion over the next five years."
    )
    res_valid = verify_quote_in_text(valid_quote, raw_text)
    assert res_valid["verified"] is True
    assert res_valid["match_type"] == "exact"
    assert raw_text[res_valid["char_offset"] :].startswith("During fiscal 2025")


def test_verify_audit_report_populates_metadata_and_exact_stats() -> None:
    raw_map = {
        "ORCL_10-Q_2025-10-10": "Note 9. We have additional uncommenced finance leases of $98.4 billion for data centers."
    }
    doc_meta_map = {
        "ORCL_10-Q_2025-10-10": {
            "doc_id": "ORCL_10-Q_2025-10-10",
            "ticker": "ORCL",
            "form": "10-Q",
            "filing_date": "2025-10-10",
            "period_label": "2025 Q3",
            "sec_url": "https://www.sec.gov/orcl.htm",
        }
    }
    report: dict[str, Any] = {
        "findings": [
            {
                "id": "F01",
                "evidence": [
                    {
                        "doc_id": "ORCL_10-Q_2025-10-10",
                        "year": 2025,
                        "quote": "We have additional uncommenced finance leases of $98.4 billion for data centers.",
                    }
                ],
            }
        ]
    }
    verified = verify_audit_report(report, raw_map, doc_meta_map)
    ev = verified["findings"][0]["evidence"][0]
    assert ev["verified"] is True
    assert ev["ticker"] == "ORCL"
    assert ev["period_label"] == "2025 Q3"
    assert ev["matched_excerpt"] == "We have additional uncommenced finance leases of $98.4 billion for data centers."
    assert verified["verification_stats"]["exact_or_normalized_quotes"] == 1


# ---------------------------------------------------------------------------
# 3. Snap 1.3 Multi-Ticker Cohort Inflection Math
# ---------------------------------------------------------------------------


def _make_snap_row(ticker: str, year: int, fdate: str, score_val: float) -> dict[str, Any]:
    return {
        "doc_id": f"{ticker}_10-K_{fdate}",
        "ticker": ticker,
        "period_label": f"FY{year}",
        "year": year,
        "form": "10-K",
        "filing_date": fdate,
        "scores": {dim: score_val for dim in RISK_DIMENSION_LABELS},
        "defensive_tone_prob": 0.5,
        "composite_risk": score_val,
        "input_tokens": 1000,
        "latency_ms": 200.0,
    }


def test_snap_multi_ticker_inflections_never_cross_subtract_different_companies() -> None:
    # Company A (NVDA) is flat at 1.0 from 2017 -> 2026 (0.0 delta)
    # Company B (ORCL) is flat at 3.4 from 2017 -> 2026 (0.0 delta)
    # Naive rows[-1] - rows[0] would falsely compute 3.4 - 1.0 = +2.4!
    rows = [
        _make_snap_row("NVDA", 2017, "2017-03-01", 1.0),
        _make_snap_row("NVDA", 2026, "2026-02-25", 1.0),
        _make_snap_row("ORCL", 2017, "2017-06-27", 3.4),
        _make_snap_row("ORCL", 2026, "2026-06-25", 3.4),
    ]
    cohort_inflections, per_ticker = compute_snap_inflections(rows)

    assert set(per_ticker.keys()) == {"NVDA", "ORCL"}
    assert all(item["delta"] == 0.0 for item in per_ticker["NVDA"])
    assert all(item["delta"] == 0.0 for item in per_ticker["ORCL"])
    assert all(item["delta"] == 0.0 for item in cohort_inflections)
    assert all(item["start_score"] == pytest.approx(2.2) for item in cohort_inflections)
    assert all(item["end_score"] == pytest.approx(2.2) for item in cohort_inflections)

    # Edge case: 1 single row for NVDA 2017 and 1 single row for ORCL 2026 -> must NOT cross-subtract
    unpaired_rows = [
        _make_snap_row("NVDA", 2017, "2017-03-01", 0.8),
        _make_snap_row("ORCL", 2026, "2026-06-25", 3.8),
    ]
    unpaired_inflections, unpaired_per_ticker = compute_snap_inflections(unpaired_rows)
    assert unpaired_inflections == []
    assert unpaired_per_ticker == {}


# ---------------------------------------------------------------------------
# 4. Analyzer SubQ API Rules & Prompt-Cache Prefix Identity
# ---------------------------------------------------------------------------


def test_stream_chat_completion_obeys_subq_savant_rules() -> None:
    captured_kwargs: dict[str, Any] = {}

    class FakeCompletions:
        def create(self, **kwargs: Any):
            captured_kwargs.update(kwargs)
            ev1 = SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(content='{"answer": "ok",'))],
            )
            ev2 = SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=1000,
                    completion_tokens=20,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=900),
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
                ),
                choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(content=' "citations": []}'))],
            )
            return [ev1, ev2]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    text, usage, _ = stream_chat_completion(
        client=fake_client,  # type: ignore[arg-type]
        model="subq-savant-1.4",
        messages=[{"role": "user", "content": "ping"}],
    )
    assert '"answer": "ok"' in text
    assert usage.prompt_tokens == 1000
    assert "temperature" not in captured_kwargs
    assert captured_kwargs["stream"] is True
    assert captured_kwargs["stream_options"] == {"include_usage": True}
    assert captured_kwargs["reasoning_effort"] == "low"
    assert captured_kwargs["max_tokens"] == 32768


def test_run_cached_followup_uses_assistant_turn_and_exact_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_messages: list[dict[str, str]] = []

    def fake_stream(client: Any, model: str, messages: list[dict[str, str]], **kwargs: Any):
        captured_messages.extend(messages)
        usage = SimpleNamespace(
            prompt_tokens=3_500_000,
            completion_tokens=150,
            prompt_tokens_details=SimpleNamespace(cached_tokens=3_495_000),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
        )
        return '{"answer": "Cross-company lease mismatch.", "citations": []}', usage, 2.5

    monkeypatch.setattr("filing_xray.analyzer.get_client", lambda api_key=None: object())
    monkeypatch.setattr("filing_xray.analyzer.stream_chat_completion", fake_stream)

    corpus = "DOCUMENT_START | DOC_ID: NVDA_10-K_2025-02-26\nSample filing text"
    sector_name = "AI Infrastructure & Hyperscaler Capex Contagion"
    tickers = ["NVDA", "MSFT", "META", "ORCL"]

    parsed, tel = run_cached_followup(
        company_name=sector_name,
        ticker="AI_CONTAGION",
        corpus_text=corpus,
        question="Compare depreciation useful lives.",
        is_sector_audit=True,
        tickers=tickers,
    )

    assert parsed["answer"] == "Cross-company lease mismatch."
    assert tel["cached_tokens"] == 3_495_000
    assert [m["role"] for m in captured_messages] == ["system", "user", "assistant", "user"]
    assert captured_messages[0]["content"] == FORENSIC_CONTAGION_SYSTEM_PROMPT
    assert captured_messages[1]["content"] == build_contagion_audit_user_prompt(
        sector_name, "AI_CONTAGION", tickers, corpus
    )

    # Also verify single-company prefix identity
    captured_messages.clear()
    run_cached_followup(
        company_name="Tesla, Inc.",
        ticker="TSLA",
        corpus_text=corpus,
        question="Trace FSD timeline.",
        is_sector_audit=False,
    )
    assert [m["role"] for m in captured_messages] == ["system", "user", "assistant", "user"]
    assert captured_messages[0]["content"] == FORENSIC_SYSTEM_PROMPT
    assert captured_messages[1]["content"] == build_single_audit_user_prompt(
        "Tesla, Inc.", "TSLA", corpus
    )


# ---------------------------------------------------------------------------
# 5. 2-Tier RAG Scaling Context Builders (64K Single-Query + 128K Multi-Query RRF)
# ---------------------------------------------------------------------------


def test_rag_64k_and_128k_rrf_builders() -> None:
    assert len(RAG_128K_SUBQUERIES) == 6
    docs = [
        FilingDoc(
            doc_id="NVDA_10-K_2025-02-26",
            ticker="NVDA",
            company_name="NVIDIA CORP",
            cik="0001045810",
            form="10-K",
            filing_date="2025-02-26",
            report_date="2025-01-26",
            year=2025,
            accession_number="1",
            primary_document="nvda.htm",
            sec_url="https://sec.gov/nvda",
            text_path="nvda.txt",
            chars=5000,
            est_tokens=1059,
        ),
        FilingDoc(
            doc_id="MSFT_10-K_2025-07-30",
            ticker="MSFT",
            company_name="MICROSOFT CORP",
            cik="0000789019",
            form="10-K",
            filing_date="2025-07-30",
            report_date="2025-06-30",
            year=2025,
            accession_number="2",
            primary_document="msft.htm",
            sec_url="https://sec.gov/msft",
            text_path="msft.txt",
            chars=5000,
            est_tokens=1059,
        ),
    ]
    raw_map = {
        "NVDA_10-K_2025-02-26": (
            "Customer concentration export controls China restrictions TSMC foundry purchase obligations " * 40
        ),
        "MSFT_10-K_2025-07-30": (
            "Uncommenced finance leases server useful life depreciation six years AI cloud capital expenditures " * 40
        ),
    }

    ctx64, meta64 = build_rag_64k_context(docs, raw_map, token_budget=64_000)
    ctx128, meta128 = build_rag_128k_multiquery_context(docs, raw_map, token_budget=128_000)

    assert meta64["chunks_retrieved"] >= 2
    assert meta64["est_rag_tokens"] <= 64_000
    assert "TICKER: NVDA" in ctx64

    assert meta128["num_subqueries"] == 6
    assert "RRF" in meta128["retrieval_strategy"]
    assert meta128["chunks_retrieved"] >= 2
    assert set(meta128["tickers_covered"]) == {"MSFT", "NVDA"}
    assert "TICKER: MSFT" in ctx128


# ---------------------------------------------------------------------------
# 6. FastAPI Endpoints (Showcases, Saved Audit, Static Showcase JSON)
# ---------------------------------------------------------------------------


def test_fastapi_showcases_and_audit_endpoints() -> None:
    client = TestClient(app)

    r_list = client.get("/api/showcases")
    assert r_list.status_code == 200
    audits = r_list.json()["audits"]
    assert isinstance(audits, list)
    tickers = {a["ticker"] for a in audits}
    assert "TSLA" in tickers
    assert all("is_sector_audit" in a and "tickers" in a and "snap_decisions" in a for a in audits)

    r_tsla = client.get("/api/audit/TSLA")
    assert r_tsla.status_code == 200
    tsla_data = r_tsla.json()
    assert tsla_data["ticker"] == "TSLA"
    assert len(tsla_data["report"]["findings"]) >= 8

    r_static = client.get("/data/showcase/TSLA.json")
    assert r_static.status_code == 200
    assert json.loads(r_static.text)["ticker"] == "TSLA"


def test_hybrid_rag_builder_and_auroc_metric() -> None:
    from filing_xray.eval_rigor import _compute_auroc, build_rag_128k_hybrid_context

    docs = [
        FilingDoc(
            doc_id="MSFT_10-K_2022-07-28",
            ticker="MSFT",
            company_name="MICROSOFT CORP",
            cik="0000789019",
            form="10-K",
            filing_date="2022-07-28",
            report_date="2022-06-30",
            year=2022,
            accession_number="1",
            primary_document="msft.htm",
            sec_url="https://sec.gov/msft",
            text_path="msft.txt",
            chars=4000,
            est_tokens=850,
        ),
        FilingDoc(
            doc_id="AMZN_10-K_2026-02-06",
            ticker="AMZN",
            company_name="AMAZON COM INC",
            cik="0001018724",
            form="10-K",
            filing_date="2026-02-06",
            report_date="2025-12-31",
            year=2025,
            accession_number="2",
            primary_document="amzn.htm",
            sec_url="https://sec.gov/amzn",
            text_path="amzn.txt",
            chars=4000,
            est_tokens=850,
        ),
    ]
    raw_map = {
        "MSFT_10-K_2022-07-28": (
            "Depreciable server useful lives increased from four years to six years impacting operating income " * 35
        ),
        "AMZN_10-K_2026-02-06": (
            "Decreased server and networking equipment depreciable life from six years to five years for AI pace " * 35
        ),
    }
    ctx_hyb, meta_hyb = build_rag_128k_hybrid_context(docs, raw_map, token_budget=128_000)
    assert meta_hyb["chunks_retrieved"] >= 2
    assert "Hybrid BM25 + TF-IDF Cosine" in meta_hyb["retrieval_strategy"]
    assert "TICKER: MSFT" in ctx_hyb and "TICKER: AMZN" in ctx_hyb

    assert _compute_auroc([0.95, 0.90, 0.85], [0.10, 0.20, 0.30]) == 1.0
    assert _compute_auroc([0.50, 0.50], [0.50, 0.50]) == 0.5


def test_agentic_grep_15turn_context_builder() -> None:
    from filing_xray.eval_rigor import build_agentic_grep_15turn_context

    docs = [
        FilingDoc(
            doc_id="MSFT_10-K_2026-07-29",
            ticker="MSFT",
            company_name="MICROSOFT CORP",
            cik="0000789019",
            form="10-K",
            filing_date="2026-07-29",
            report_date="2026-06-30",
            year=2026,
            accession_number="1",
            primary_document="msft26.htm",
            sec_url="https://sec.gov/msft26",
            text_path="msft26.txt",
            chars=4500,
            est_tokens=950,
        ),
        FilingDoc(
            doc_id="ORCL_10-K_2026-06-22",
            ticker="ORCL",
            company_name="ORACLE CORP",
            cik="0001341439",
            form="10-K",
            filing_date="2026-06-22",
            report_date="2026-05-31",
            year=2026,
            accession_number="2",
            primary_document="orcl26.htm",
            sec_url="https://sec.gov/orcl26",
            text_path="orcl26.txt",
            chars=4500,
            est_tokens=950,
        ),
    ]
    raw_map = {
        "MSFT_10-K_2026-07-29": (
            "Note 13 Leases. We have additional leases, primarily datacenters, that have not yet commenced of $329.1 billion. "
            * 30
        ),
        "ORCL_10-K_2026-06-22": (
            "Note 9 Commitments. Additional uncommenced datacenter lease commitments totaled $260 billion and remaining performance obligations grew. "
            * 30
        ),
    }

    ctx_grep, meta_grep = build_agentic_grep_15turn_context(docs, raw_map, token_budget=128_000)
    assert meta_grep["turns"] == 15
    assert meta_grep["est_rag_tokens"] <= 128_000
    assert meta_grep["chunks_retrieved"] >= 2
    assert set(meta_grep["tickers_covered"]) == {"MSFT", "ORCL"}
    assert "329.1 billion" in ctx_grep and "260 billion" in ctx_grep


def test_readme_claims_match_json_artifacts() -> None:
    """CI drift guard: assert headline metrics in README.md match committed JSON showcase & eval artifacts."""
    repo_root = Path(__file__).resolve().parent.parent
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    rigor = json.loads((repo_root / "docs" / "rigor_eval.json").read_text(encoding="utf-8"))

    showcase_ids = ["BIGTECH_5", "AI_CONTAGION", "TSLA_PROXIES", "TSLA", "NVDA"]
    total_filings = 0
    total_findings = 0
    total_verified_quotes = 0
    total_quotes = 0
    total_snap_decisions = 0

    for sid in showcase_ids:
        payload = json.loads((repo_root / "data" / "showcase" / f"{sid}.json").read_text(encoding="utf-8"))
        ptok = int(payload["telemetry"]["prompt_tokens"])
        n_filings = len(payload["filings"])
        n_findings = len(payload["report"]["findings"])
        vstats = payload["report"]["verification_stats"]
        f_ver = int(vstats["verified_quotes"])
        f_tot = int(vstats["total_quotes"])
        qa_ver = sum(
            1 for q in payload.get("sample_qa", []) for c in q.get("citations", []) if c.get("verified")
        )
        qa_tot = sum(len(q.get("citations", [])) for q in payload.get("sample_qa", []))
        snap_dec = int(payload["snap_analysis"]["telemetry"]["total_decisions"])

        assert f"{ptok:,}" in readme, f"Missing exact prompt_tokens {ptok:,} for {sid} in README.md"
        assert f"`{f_ver}/{f_tot}` + `{qa_ver}/{qa_tot}`" in readme, f"Missing quote breakdown for {sid} in README.md"
        assert str(snap_dec) in readme, f"Missing Snap decisions {snap_dec} for {sid} in README.md"

        total_filings += n_filings
        total_findings += n_findings
        total_verified_quotes += f_ver + qa_ver
        total_quotes += f_tot + qa_tot
        total_snap_decisions += snap_dec

    assert f"{total_filings} filing passes" in readme
    assert f"**{total_findings}**" in readme
    assert f"`{total_verified_quotes} / {total_quotes}`" in readme
    assert f"`{total_snap_decisions:,}` decisions" in readme

    coret = rigor["noncircular_coretrieval"]
    tf = coret["total_findings"]
    for key in (
        "findings_coretrieved_64k",
        "findings_coretrieved_128k_rrf",
        "findings_coretrieved_128k_hybrid",
        "findings_coretrieved_128k_grep15",
    ):
        val = coret[key]
        assert f"`{val} / {tf}`" in readme, f"Missing {key} ({val} / {tf}) in README.md"

    ext = rigor["external_ground_truth"]
    te = ext["total_events"]
    for key in (
        "rag_64k_coretrieved",
        "rag_128k_rrf_coretrieved",
        "rag_128k_hybrid_coretrieved",
        "grep_15t_128k_coretrieved",
        "savant_full_context_surfaced",
    ):
        val = ext[key]
        assert f"`{val} / {te}`" in readme, f"Missing external ground truth {key} ({val} / {te}) in README.md"

    auroc = rigor["snap_negative_controls"]["auroc_noul_discrimination"]
    assert f"AUROC = {auroc:.3f}" in readme

    # Also verify context-tier totals & pre-registered backtest totals match README
    long_total = sum(
        json.loads((repo_root / "data" / "showcase" / f"{sid}.json").read_text(encoding="utf-8"))["context_summary"]["long_context"]
        for sid in showcase_ids
    )
    assert f"{long_total} of {total_findings} findings" in readme

    bt_res = json.loads((repo_root / "data" / "backtest" / "results.json").read_text(encoding="utf-8"))
    bt_adj = json.loads((repo_root / "data" / "backtest" / "adjudication.json").read_text(encoding="utf-8"))
    assert f"**{bt_res['case_hits']} / {bt_res['cases_run']}**" in readme
    assert f"**{bt_adj['adjudicated_case_hits']} / {bt_res['cases_run']}**" in readme
    assert f"**{bt_res['control_hits']} / {bt_res['controls_run']}**" in readme


def test_byok_runtime_and_inline_verifier_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from filing_xray import edgar as edgar_mod

    monkeypatch.setattr(edgar_mod, "FILINGS_DIR", tmp_path)
    tdir = tmp_path / "COST"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "COST_10-K_2022-10-05.txt").write_text(
        "Item 7. Membership fee revenue totaled $4,224 million in fiscal 2022 with renewal rates at 92.6% in the US and Canada. "
        + ("Standard retail warehouse operations disclosure text. " * 25),
        encoding="utf-8",
    )
    (tdir / "COST_10-K_2025-10-08.txt").write_text(
        "Item 7. Membership fee revenue reached $5,180 million following the September 2024 annual fee increase. "
        + ("Standard retail warehouse operations disclosure text. " * 25),
        encoding="utf-8",
    )

    client = TestClient(app)
    rt = client.get("/api/runtime")
    assert rt.status_code == 200
    assert "serverless" in rt.json() and "default_model" in rt.json()

    raw_llm_json = json.dumps(
        {
            "executive_summary": "Costco expanded membership revenue across FY2022-FY2025.",
            "findings": [
                {
                    "id": "F01",
                    "category": "SILENT_RISK_SHIFT",
                    "severity": "MEDIUM",
                    "title": "Membership fee revenue trajectory across fee increase",
                    "summary": "Comparison of FY2022 and FY2025 membership fee disclosures.",
                    "why_rag_misses_this": "Spans multi-year 10-Ks.",
                    "timeline_span": "2022 -> 2025",
                    "topic": "Membership Fees",
                    "tickers_involved": ["COST"],
                    "evidence": [
                        {
                            "doc_id": "COST_10-K_2022-10-05",
                            "ticker": "COST",
                            "year": 2022,
                            "section": "Item 7. MD&A",
                            "quote": "Membership fee revenue totaled $4,224 million in fiscal 2022 with renewal rates at 92.6% in the US and Canada.",
                            "interpretation": "FY2022 baseline.",
                        },
                        {
                            "doc_id": "COST_10-K_2025-10-08",
                            "ticker": "COST",
                            "year": 2025,
                            "section": "Item 7. MD&A",
                            "quote": "Membership fee revenue reached $5,180 million following the September 2024 annual fee increase.",
                            "interpretation": "FY2025 post-increase figure.",
                        },
                    ],
                }
            ],
            "evolution_tracks": [],
        }
    )

    ver = client.post(
        "/api/verify-inline",
        json={
            "ticker": "COST",
            "company_name": "COSTCO WHOLESALE CORP",
            "cik": "0000909832",
            "corpus_stats": {"num_filings": 2, "year_start": 2022, "year_end": 2025, "est_tokens": 120},
            "filings": [
                {
                    "doc_id": "COST_10-K_2022-10-05",
                    "ticker": "COST",
                    "company_name": "COSTCO WHOLESALE CORP",
                    "form": "10-K",
                    "year": 2022,
                    "filing_date": "2022-10-05",
                    "report_date": "2022-08-28",
                    "sec_url": "https://www.sec.gov/Archives/edgar/data/909832/cost22.htm",
                    "chars": 118,
                    "est_tokens": 30,
                },
                {
                    "doc_id": "COST_10-K_2025-10-08",
                    "ticker": "COST",
                    "company_name": "COSTCO WHOLESALE CORP",
                    "form": "10-K",
                    "year": 2025,
                    "filing_date": "2025-10-08",
                    "report_date": "2025-08-31",
                    "sec_url": "https://www.sec.gov/Archives/edgar/data/909832/cost25.htm",
                    "chars": 103,
                    "est_tokens": 26,
                },
            ],
            "raw_output": raw_llm_json,
            "usage": {"prompt_tokens": 120, "completion_tokens": 90},
            "latency_seconds": 12.4,
        },
    )
    assert ver.status_code == 200
    body = ver.json()
    assert body["report"]["verification_stats"]["verified_quotes"] == 2
    assert body["context_summary"]["findings"] == 1
    assert "context_metrics" in body["report"]["findings"][0]


def test_empirical_ablation_and_discrepancy_artifacts_match_readme() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    readme = (repo_root / "README.md").read_text(encoding="utf-8")

    disc = json.loads((repo_root / "docs" / "internal_discrepancies.json").read_text(encoding="utf-8"))
    ab1m = json.loads((repo_root / "docs" / "ablation_1m_vs_4m.json").read_text(encoding="utf-8"))
    re_ab = json.loads((repo_root / "docs" / "reasoning_effort_ablation.json").read_text(encoding="utf-8"))
    p2_res = json.loads((repo_root / "data" / "backtest" / "phase2_results.json").read_text(encoding="utf-8"))
    p2_adj = json.loads((repo_root / "data" / "backtest" / "phase2_adjudication.json").read_text(encoding="utf-8"))

    # 1. Internal discrepancies: all retained quotes must be verified=True
    discoveries = disc["verified_discoveries"]
    assert len(discoveries) == 4
    for item in discoveries:
        evs = item["evidence"]
        assert len(evs) >= 2
        assert all(ev.get("verified") is True for ev in evs)
    assert "70,757" in readme and "68,854" in readme and "132,298,849,867" in readme

    # 2. 1M vs 3.74M ablation claims match README
    ptok_1m = ab1m["live_1m_audit_output"]["telemetry"]["prompt_tokens"]
    rec_full = ab1m["headline_comparison"]["live_1m_recovery_of_4m_findings"]["full_recovery_count"]
    assert f"{ptok_1m:,}" in readme
    assert f"`{rec_full} / 14`" in readme

    # 3. reasoning_effort low vs max claims match README
    ge_cmp = re_ab["aggregate_comparison"]["ge_power_insurance_885k_tokens"]
    assert f"{ge_cmp['reasoning_tokens_low']:,} → {ge_cmp['reasoning_tokens_max']:,}" in readme
    assert "108 / 108" in readme

    # 4. Phase 2 backtest claims match README
    assert f"**{p2_res['case_hits']} / {p2_res['cases_run']}**" in readme
    assert f"**{p2_adj['adjudicated_case_hits']} / {p2_res['cases_run']}**" in readme





