"""Tests for the point-in-time enforcement backtest: cutoff, scoring rule and pre-registered cases."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from filing_xray.backtest import load_cases, run_id, score_all, score_run
from filing_xray import edgar

CASE = {
    "id": "TOY",
    "ticker": "AAA",
    "control_ticker": "BBB",
    "filed_before": "2018-11-15",
    "violation_window": ["2017-05-01", "2018-03-31"],
    "topic_regex": "crypto|mining",
}


def _payload(findings, control=False):
    return {
        "run_id": run_id(CASE, control),
        "is_control": control,
        "ticker": "BBB" if control else "AAA",
        "filings": [
            {"doc_id": "A_10-K_2016", "filing_date": "2016-03-01"},
            {"doc_id": "A_10-Q_2017", "filing_date": "2017-08-20"},
            {"doc_id": "A_10-K_2018", "filing_date": "2018-02-28"},
        ],
        "telemetry": {"prompt_tokens": 1000},
        "report": {"findings": findings},
    }


def _finding(fid, title, docs, verified=True):
    return {
        "id": fid,
        "title": title,
        "summary": "",
        "fully_verified": verified,
        "evidence": [{"doc_id": d, "quote": "q"} for d in docs],
    }


def test_hit_requires_topic_verified_quotes_and_a_window_filing() -> None:
    hit = score_run(_payload([_finding("F01", "Crypto mining demand", ["A_10-K_2016", "A_10-Q_2017"])]), CASE)
    assert hit["hit"] and hit["matches"][0]["window_filings"] == ["A_10-Q_2017"]

    outside = score_run(_payload([_finding("F01", "Crypto mining demand", ["A_10-K_2016"])]), CASE)
    assert not outside["hit"]

    unverified = score_run(_payload([_finding("F01", "Crypto", ["A_10-Q_2017"], verified=False)]), CASE)
    assert not unverified["hit"]

    off_topic = score_run(_payload([_finding("F01", "Supply commitments", ["A_10-Q_2017"])]), CASE)
    assert not off_topic["hit"]


def test_score_all_separates_cases_and_controls(tmp_path: Path) -> None:
    (tmp_path / f"{run_id(CASE, False)}.json").write_text(
        json.dumps(_payload([_finding("F01", "Mining", ["A_10-K_2018"])])), encoding="utf-8"
    )
    (tmp_path / f"{run_id(CASE, True)}.json").write_text(
        json.dumps(_payload([_finding("F02", "Leases", ["A_10-K_2018"])], control=True)), encoding="utf-8"
    )
    res = score_all(runs_dir=tmp_path, cases=[CASE])
    assert (res["case_hits"], res["cases_run"], res["control_hits"], res["controls_run"]) == (1, 1, 0, 1)


def test_preregistered_cases_are_well_formed() -> None:
    cases = load_cases()
    assert len(cases) >= 4
    for c in cases:
        re.compile(c["topic_regex"])
        start, end = c["violation_window"]
        assert start <= end <= c["filed_before"]
        assert c["enforcement"]["url"].startswith("https://www.sec.gov/")
        assert c["ticker"] != c["control_ticker"]


class _Resp:
    def __init__(self, data):
        self._data = data
        self.status_code = 200
        self.text = "<html><body>" + "filing text " * 200 + "</body></html>"

    def json(self):
        return self._data

    def raise_for_status(self):
        return None


def test_filed_before_cutoff_excludes_later_filings_and_reads_archived_10qs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recent = {
        "form": ["10-Q", "10-K", "10-Q"],
        "filingDate": ["2019-01-10", "2018-02-28", "2018-11-20"],
        "reportDate": ["2018-12-31", "2018-01-28", "2018-10-28"],
        "accessionNumber": ["0001-19-1", "0001-18-1", "0001-18-2"],
        "primaryDocument": ["q.htm", "k.htm", "q2.htm"],
    }
    archive = {
        "form": ["10-Q", "10-K"],
        "filingDate": ["2017-08-23", "2017-03-01"],
        "reportDate": ["2017-07-30", "2017-01-29"],
        "accessionNumber": ["0001-17-1", "0001-17-2"],
        "primaryDocument": ["q3.htm", "k2.htm"],
    }

    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url):
            if url.endswith("CIK-old.json"):
                return _Resp(archive)
            if "submissions/CIK" in url:
                return _Resp({"filings": {"recent": recent, "files": [{"name": "CIK-old.json"}]}})
            return _Resp({})

    monkeypatch.setattr(edgar, "FILINGS_DIR", tmp_path)
    monkeypatch.setattr(edgar, "resolve_ticker", lambda t: ("0000000001", "TOY CORP"))
    monkeypatch.setattr(edgar.httpx, "Client", _Client)
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)

    _, _, docs = edgar.fetch_company_filings(
        "TOY", years=3, include_10q=3, write_manifest=False, filed_before="2018-11-15"
    )
    dates = [d.filing_date for d in docs]
    assert dates == sorted(dates)
    assert all(d < "2018-11-15" for d in dates)
    assert "2017-08-23" in dates  # archived 10-Q was picked up
    assert "2017-03-01" in dates  # archived 10-K was picked up
    assert "2018-11-20" not in dates and "2019-01-10" not in dates


def test_committed_runs_rescore_to_committed_results_and_adjudication() -> None:
    base = ROOT / "data" / "backtest"
    if not (base / "results.json").exists():
        pytest.skip("no committed backtest runs")
    committed = json.loads((base / "results.json").read_text(encoding="utf-8"))
    fresh = score_all()
    assert fresh == committed, "results.json is stale; run `python -m filing_xray backtest-score`"
    adj = json.loads((base / "adjudication.json").read_text(encoding="utf-8"))
    for r in fresh["runs"]:
        a = adj["runs"][r["run_id"]]
        assert a["rule_hit"] == r["hit"]
        assert not a["on_topic"] or a["rule_hit"], "an adjudicated hit must also satisfy the pre-registered rule"
    cases = [adj["runs"][r["run_id"]] for r in fresh["runs"] if not r["is_control"]]
    controls = [adj["runs"][r["run_id"]] for r in fresh["runs"] if r["is_control"]]
    assert adj["adjudicated_case_hits"] == sum(a["on_topic"] for a in cases)
    assert adj["adjudicated_control_hits"] == sum(a["on_topic"] for a in controls)


def test_phase2_preregistered_runs_rescore_and_have_zero_cutoff_leaks() -> None:
    import hashlib

    base = ROOT / "data" / "backtest"
    p2_cases_path = base / "phase2_cases.json"
    p2_results_path = base / "phase2_results.json"
    p2_adj_path = base / "phase2_adjudication.json"
    p2_runs_dir = base / "phase2_runs"
    if not p2_results_path.exists():
        pytest.skip("no committed phase 2 backtest runs")

    p2_cases = load_cases(p2_cases_path)
    assert len(p2_cases) == 4
    for c in p2_cases:
        re.compile(c["topic_regex"])
        start, end = c["violation_window"]
        assert start <= end <= c["filed_before"]
        assert c["enforcement"]["url"].startswith("https://www.sec.gov/")
        assert c["ticker"] != c["control_ticker"]

    expected_sha = hashlib.sha256(p2_cases_path.read_bytes()).hexdigest()
    committed = json.loads(p2_results_path.read_text(encoding="utf-8"))
    adj = json.loads(p2_adj_path.read_text(encoding="utf-8"))
    assert committed["phase2_cases_sha256"] == expected_sha
    assert adj["phase2_cases_sha256"] == expected_sha

    fresh = score_all(runs_dir=p2_runs_dir, cases=p2_cases)
    assert {"phase": 2, "phase2_cases_sha256": expected_sha, **fresh} == committed

    case_by_id = {c["id"]: c for c in p2_cases}
    for r in fresh["runs"]:
        run_payload = json.loads((p2_runs_dir / f"{r['run_id']}.json").read_text(encoding="utf-8"))
        cutoff = case_by_id[r["case_id"]]["filed_before"]
        assert all(f["filing_date"] < cutoff for f in run_payload["filings"])

        a = adj["runs"][r["run_id"]]
        assert a["rule_hit"] == r["hit"]
        assert not a["on_topic"] or a["rule_hit"]

    cases = [adj["runs"][r["run_id"]] for r in fresh["runs"] if not r["is_control"]]
    controls = [adj["runs"][r["run_id"]] for r in fresh["runs"] if r["is_control"]]
    assert adj["adjudicated_case_hits"] == sum(a["on_topic"] for a in cases)
    assert adj["adjudicated_control_hits"] == sum(a["on_topic"] for a in controls)

