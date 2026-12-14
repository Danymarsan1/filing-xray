"""Tests for evidence-span context metrics, the editorial layer, and showcase data integrity."""

from __future__ import annotations

from dataclasses import asdict
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from filing_xray.context_metrics import (
    RAG_WINDOW_TOKENS,
    _doc_layout,
    annotate_audit,
    apply_editorial,
    finding_context_metrics,
    load_editorial,
    summarize,
)
from filing_xray.edgar import CHARS_PER_TOKEN, FilingDoc, load_corpus_text

SHOWCASE_DIR = ROOT / "data" / "showcase"
SHOWCASE_IDS = sorted(p.stem for p in SHOWCASE_DIR.glob("*.json") if p.stem != "index")


def _load(audit_id: str) -> dict:
    return json.loads((SHOWCASE_DIR / f"{audit_id}.json").read_text(encoding="utf-8"))


def _doc(tmp_path: Path, doc_id: str, ticker: str, form: str, body: str) -> FilingDoc:
    path = tmp_path / f"{doc_id}.txt"
    path.write_text(body, encoding="utf-8")
    return FilingDoc(
        doc_id=doc_id,
        ticker=ticker,
        company_name=f"{ticker} INC",
        cik="0000000001",
        form=form,
        filing_date="2025-02-26",
        report_date="2025-01-26",
        year=2025,
        accession_number="0000000001-25-000001",
        primary_document="x.htm",
        sec_url="https://www.sec.gov/x.htm",
        text_path=str(path),
        chars=len(body),
        est_tokens=int(len(body) / CHARS_PER_TOKEN),
    )


@pytest.mark.parametrize("is_sector", [False, True])
def test_layout_matches_the_exact_packed_savant_corpus(tmp_path: Path, is_sector: bool) -> None:
    docs = [
        _doc(tmp_path, "AAA_10-K_2017", "AAA", "10-K", "alpha " * 500 + "NEEDLE-ONE here. " + "beta " * 300),
        _doc(tmp_path, "AAA_DEF-14A_2020", "AAA", "DEF 14A", "gamma " * 900),
        _doc(tmp_path, "BBB_10-Q_2025", "BBB", "10-Q", "delta " * 700 + "NEEDLE-TWO there. " + "eps " * 50),
    ]
    corpus, raw_map = load_corpus_text(docs, is_sector_audit=is_sector)
    audit = {
        "ticker": "COHORT",
        "company_name": "Cohort",
        "is_sector_audit": is_sector,
        "filings": [asdict(d) for d in docs],
    }
    layout = _doc_layout(audit)
    for doc_id, needle in (("AAA_10-K_2017", "NEEDLE-ONE"), ("BBB_10-Q_2025", "NEEDLE-TWO")):
        offset = raw_map[doc_id].index(needle)
        assert corpus.index(needle) == layout[doc_id]["body_start"] + offset

    finding = {
        "evidence": [
            {"doc_id": "AAA_10-K_2017", "ticker": "AAA", "char_offset": raw_map["AAA_10-K_2017"].index("NEEDLE-ONE")},
            {"doc_id": "BBB_10-Q_2025", "ticker": "BBB", "char_offset": raw_map["BBB_10-Q_2025"].index("NEEDLE-TWO")},
        ]
    }
    m = finding_context_metrics(finding, layout)
    expected = int((corpus.index("NEEDLE-TWO") - corpus.index("NEEDLE-ONE")) / CHARS_PER_TOKEN)
    assert m["evidence_span_tokens"] == expected
    assert m["cross_company"] and m["cross_form"]
    assert m["distinct_filings"] == 2


def test_context_tiers_follow_the_documented_thresholds() -> None:
    chars_per_window = int(RAG_WINDOW_TOKENS * CHARS_PER_TOKEN)
    layout = {
        "A1": {"index": 0, "body_start": 0, "form": "10-K", "ticker": "AAA"},
        "A2": {"index": 1, "body_start": chars_per_window * 2, "form": "10-K", "ticker": "AAA"},
        "B1": {"index": 2, "body_start": chars_per_window * 3, "form": "10-K", "ticker": "BBB"},
        "A3": {"index": 3, "body_start": 1000, "form": "10-K", "ticker": "AAA"},
    }

    def tier(*pairs):
        ev = [{"doc_id": d, "char_offset": o} for d, o in pairs]
        return finding_context_metrics({"evidence": ev}, layout)["context_tier"]

    assert tier(("A1", 0), ("A3", 10)) == "local"
    assert tier(("A1", 0), ("A2", 0)) == "cross_filing"
    assert tier(("A1", 0), ("B1", 0)) == "long_context"


def test_missing_offsets_never_inflate_the_span() -> None:
    layout = {"A1": {"index": 0, "body_start": 0, "form": "10-K", "ticker": "AAA"}}
    m = finding_context_metrics({"evidence": [{"doc_id": "A1", "char_offset": None}]}, layout)
    assert m["evidence_span_tokens"] == 0
    assert m["context_tier"] == "local"


def test_editorial_layer_keeps_model_output_and_is_idempotent() -> None:
    audit = _load("NVDA")
    original = copy.deepcopy(audit["report"]["findings"])
    editorial = load_editorial()
    apply_editorial(audit, editorial)
    once = copy.deepcopy(audit)
    apply_editorial(audit, editorial)
    assert audit == once
    for before, after in zip(original, audit["report"]["findings"]):
        assert after["title"] == before["title"]
        assert after["evidence"] == before["evidence"]
        assert after.get("snap_verification") == before.get("snap_verification")


def test_editorial_entries_point_at_real_findings() -> None:
    editorial = load_editorial()
    for section in ("titles", "external_validation"):
        for audit_id, entries in editorial[section].items():
            ids = {f["id"] for f in _load(audit_id)["report"]["findings"]}
            missing = set(entries) - ids
            assert not missing, f"{section}/{audit_id} references unknown findings {missing}"
    for entries in editorial["external_validation"].values():
        for v in entries.values():
            assert v["url"].startswith("https://")
            assert v["kind"] in {"regulator", "court"}
            assert v["note"] and v["label"]


@pytest.mark.parametrize("audit_id", SHOWCASE_IDS)
def test_committed_showcases_are_annotated_and_consistent(audit_id: str) -> None:
    audit = _load(audit_id)
    stored = {f["id"]: f["context_metrics"] for f in audit["report"]["findings"]}
    recomputed = annotate_audit(copy.deepcopy(audit))
    for f in recomputed["report"]["findings"]:
        assert f["context_metrics"] == stored[f["id"]], f"{audit_id} {f['id']} metrics are stale; run `annotate`"
    assert audit["context_summary"] == summarize(recomputed)


@pytest.mark.parametrize("audit_id", SHOWCASE_IDS)
def test_every_committed_quote_is_verified_and_inside_its_snippet(audit_id: str) -> None:
    for f in _load(audit_id)["report"]["findings"]:
        assert f["evidence"], f"{audit_id} {f['id']} has no evidence"
        assert len({e["doc_id"] for e in f["evidence"]}) >= 2, f"{audit_id} {f['id']} cites a single filing"
        for e in f["evidence"]:
            assert e["verified"] is True
            assert isinstance(e["char_offset"], int) and e["char_offset"] >= 0
            assert e["sec_url"].startswith("https://www.sec.gov/Archives/edgar/data/")
            if e.get("match_type") == "exact":
                assert e["quote"] in e["context_snippet"]
