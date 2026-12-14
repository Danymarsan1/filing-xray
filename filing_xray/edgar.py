"""SEC EDGAR public API fetcher, iXBRL-safe HTML cleaner, and auto-hydrating multi-year corpus builder."""

from __future__ import annotations

import json
import re
import time
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from .config import FILINGS_DIR, SEC_USER_AGENT, SHOWCASE_DIR

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data"

# Calibrated from actual SubQ Savant BPE tokenizer counts on SEC filings:
# 5.02M chars = 1.059M tokens, 3.46M chars = 715K tokens -> ~4.72 chars/token
CHARS_PER_TOKEN = 4.72

_BLOCK_TAGS = [
    "p",
    "div",
    "tr",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "br",
    "hr",
    "table",
    "section",
    "article",
    "blockquote",
]


def compute_period_label(form: str, filing_date: str, report_date: str, year: int) -> str:
    """Compute a compact UI period label distinguishing 10-Ks (FY2025), 10-Qs (2026 Q2), and Proxies (2026 Proxy)."""
    clean_form = (form or "").strip().upper()
    if clean_form == "DEF 14A" or "14A" in clean_form:
        return f"{year} Proxy"
    if clean_form.startswith("10-K") or clean_form == "20-F":
        return f"FY{year}"
    if clean_form.startswith("10-Q"):
        date_str = (report_date or filing_date or "").strip()
        m = re.match(r"^(\d{4})-(\d{2})", date_str)
        if m:
            yr = year or int(m.group(1))
            month = int(m.group(2))
            q = max(1, min(4, (month - 1) // 3 + 1))
            return f"{yr} Q{q}"
        return f"{year} 10-Q"
    return f"{year} {clean_form}".strip()


@dataclass
class FilingDoc:
    doc_id: str
    ticker: str
    company_name: str
    cik: str
    form: str
    filing_date: str
    report_date: str
    year: int
    accession_number: str
    primary_document: str
    sec_url: str
    text_path: str
    chars: int
    est_tokens: int
    period_label: str = ""

    def __post_init__(self) -> None:
        if not self.period_label:
            self.period_label = compute_period_label(
                self.form, self.filing_date, self.report_date, self.year
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FilingDoc":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def _headers() -> dict[str, str]:
    return {
        "User-Agent": SEC_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }


def resolve_ticker(ticker: str) -> tuple[str, str]:
    """Return (zero-padded 10-digit CIK, company title) for a US stock ticker."""
    ticker_upper = ticker.strip().upper()
    cache_file = FILINGS_DIR / "_company_tickers.json"

    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 86400 * 7:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        with httpx.Client(headers=_headers(), timeout=30.0, follow_redirects=True) as client:
            resp = client.get(TICKERS_URL)
            resp.raise_for_status()
            data = resp.json()
            cache_file.write_text(json.dumps(data), encoding="utf-8")

    for entry in data.values():
        if str(entry.get("ticker", "")).upper() == ticker_upper:
            cik = str(entry["cik_str"]).zfill(10)
            title = str(entry.get("title", ticker_upper))
            return cik, title

    raise ValueError(f"Ticker '{ticker_upper}' not found in SEC EDGAR company_tickers.json")


def clean_sec_html(html: str) -> str:
    """Extract clean, readable text from an SEC EDGAR HTML/iXBRL filing without losing inline XBRL numbers."""
    soup = BeautifulSoup(html, "lxml")

    # Remove hidden XBRL headers/sections, scripts, styles, and invisible elements
    for tag in soup.find_all(re.compile(r"^(?:script|style|noscript|ix:header|ix:hidden)$", re.I)):
        if not getattr(tag, "decomposed", False):
            tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        if not getattr(tag, "decomposed", False):
            tag.decompose()

    # Preserve explicit line breaks inside <pre> blocks if present
    for pre in soup.find_all("pre"):
        if not getattr(pre, "decomposed", False):
            for node in list(pre.descendants):
                if isinstance(node, str) and "\n" in node:
                    node.replace_with(node.replace("\r\n", "\u2029").replace("\n", "\u2029"))

    # Separate adjacent table cells with a space so cell contents don't glue together
    for cell in soup.find_all(["td", "th"]):
        if not getattr(cell, "decomposed", False) and cell.parent is not None:
            cell.insert_after(" ")

    # Surround block elements with paragraph-break sentinels while keeping inline spans / ix:nonFraction tags intact
    for blk in soup.find_all(_BLOCK_TAGS):
        if not getattr(blk, "decomposed", False) and blk.parent is not None:
            blk.insert_before("\u2029")
            blk.insert_after("\u2029")

    text = soup.get_text(separator="")
    text = text.replace("\xa0", " ").replace("\u200b", "")

    if "\u2029" in text:
        # Collapse raw HTML source-file line wraps into inline spaces, splitting only on real HTML block boundaries
        raw_lines = text.replace("\r", " ").replace("\n", " ").split("\u2029")
    else:
        raw_lines = text.splitlines()

    lines: list[str] = []
    for raw_line in raw_lines:
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        # Re-attach split currency signs ("$ 95.2" -> "$95.2") and percentages ("1 %" -> "1%")
        line = re.sub(r"\$\s+(?=\d)", "$", line)
        line = re.sub(r"(?<=\d)\s+%", "%", line)
        if line.lower() == "table of contents":
            continue
        # Skip pure decorative divider lines (never contains digits)
        if re.fullmatch(r"[-_=*•·|\s]{2,}", line):
            continue
        # Skip pure standalone page markers ("Page 12", "- 12 -"), never raw numeric values
        if re.fullmatch(r"(?:page\s+\d+|-\s*\d{1,3}\s*-)", line, re.I):
            continue
        lines.append(line)

    return "\n".join(lines)


def fetch_company_filings(
    ticker: str,
    years: int = 10,
    include_10q: int = 4,
    max_total_tokens: int = 3_400_000,
    progress_cb: Optional[Callable[[str], None]] = None,
    force_refresh: bool = False,
    include_def14a: int = 0,
    write_manifest: bool = True,
    filed_before: Optional[str] = None,
) -> tuple[str, str, list[FilingDoc]]:
    """Download and clean up to `years` of 10-K filings + `include_10q` 10-Q + `include_def14a` DEF 14A filings.

    `filed_before` (YYYY-MM-DD) keeps only filings filed strictly before that date, for
    point-in-time backtests; older 10-Qs are then also taken from the archive index files.

    Returns (cik, company_name, list[FilingDoc]) sorted chronologically (oldest -> newest).
    """
    ticker_upper = ticker.strip().upper()
    if progress_cb:
        progress_cb(f"Resolving {ticker_upper} on SEC EDGAR...")

    cik, company_name = resolve_ticker(ticker_upper)
    ticker_dir = FILINGS_DIR / ticker_upper
    ticker_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ticker_dir / "manifest.json"

    with httpx.Client(headers=_headers(), timeout=45.0, follow_redirects=True) as client:
        sub_url = SUBMISSIONS_URL.format(cik=cik)
        if progress_cb:
            progress_cb(f"Fetching submission index for {company_name} (CIK {cik})...")
        resp = client.get(sub_url)
        resp.raise_for_status()
        sub = resp.json()

        recent = sub.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        selected_10k = []
        selected_10q = []
        selected_def14a = []

        def _take(form: str, fdate: str, rdate: str, acc: str, pdoc: str) -> None:
            if filed_before and fdate >= filed_before:
                return
            if form == "10-K" and len(selected_10k) < years:
                selected_10k.append((form, fdate, rdate, acc, pdoc))
            elif form == "10-Q" and len(selected_10q) < include_10q:
                selected_10q.append((form, fdate, rdate, acc, pdoc))
            elif form == "DEF 14A" and len(selected_def14a) < include_def14a:
                selected_def14a.append((form, fdate, rdate, acc, pdoc))

        def _need_more() -> bool:
            return (
                len(selected_10k) < years
                or len(selected_def14a) < include_def14a
                or (bool(filed_before) and len(selected_10q) < include_10q)
            )

        for form, fdate, rdate, acc, pdoc in zip(
            forms, filing_dates, report_dates, accessions, primary_docs
        ):
            _take(form, fdate, rdate, acc, pdoc)

        # Check older archive JSON files if we need more filings
        if _need_more():
            for extra_file in sub.get("filings", {}).get("files", []):
                if not _need_more():
                    break
                extra_name = extra_file.get("name")
                if not extra_name:
                    continue
                time.sleep(0.2)
                extra_resp = client.get(f"https://data.sec.gov/submissions/{extra_name}")
                if extra_resp.status_code != 200:
                    continue
                ex = extra_resp.json()
                for form, fdate, rdate, acc, pdoc in zip(
                    ex.get("form", []),
                    ex.get("filingDate", []),
                    ex.get("reportDate", []),
                    ex.get("accessionNumber", []),
                    ex.get("primaryDocument", []),
                ):
                    if form == "10-Q" and not filed_before:
                        continue  # live audits keep only the most recent 10-Qs
                    _take(form, fdate, rdate, acc, pdoc)

        selected = selected_10k + selected_10q + selected_def14a
        # Sort chronologically oldest -> newest
        selected.sort(key=lambda x: x[1])

        docs: list[FilingDoc] = []
        cik_int = str(int(cik))

        for idx, (form, fdate, rdate, acc, pdoc) in enumerate(selected, 1):
            acc_nodash = acc.replace("-", "")
            sec_url = f"{ARCHIVE_BASE}/{cik_int}/{acc_nodash}/{pdoc}"
            eff_rdate = rdate or fdate
            year = int((fdate if form == "DEF 14A" else eff_rdate)[:4])
            safe_form = re.sub(r"[/\s]+", "-", form.strip())
            doc_id = f"{ticker_upper}_{safe_form}_{fdate}"
            txt_file = ticker_dir / f"{doc_id}.txt"
            period_label = compute_period_label(form, fdate, eff_rdate, year)

            if not force_refresh and txt_file.exists() and txt_file.stat().st_size > 1000:
                cleaned = txt_file.read_text(encoding="utf-8")
                if progress_cb:
                    progress_cb(f"[{idx}/{len(selected)}] Loaded cached {doc_id} ({len(cleaned):,} chars)")
            else:
                if progress_cb:
                    progress_cb(f"[{idx}/{len(selected)}] Downloading {doc_id} from SEC EDGAR...")
                time.sleep(0.2)  # Polite SEC EDGAR rate limit (<5 req/s)
                f_resp = client.get(sec_url)
                f_resp.raise_for_status()
                cleaned = clean_sec_html(f_resp.text)
                txt_file.write_text(cleaned, encoding="utf-8")

            chars = len(cleaned)
            est_tokens = int(chars / CHARS_PER_TOKEN)
            docs.append(
                FilingDoc(
                    doc_id=doc_id,
                    ticker=ticker_upper,
                    company_name=company_name,
                    cik=cik,
                    form=form,
                    filing_date=fdate,
                    report_date=eff_rdate,
                    year=year,
                    accession_number=acc,
                    primary_document=pdoc,
                    sec_url=sec_url,
                    text_path=str(txt_file),
                    chars=chars,
                    est_tokens=est_tokens,
                    period_label=period_label,
                )
            )

    # Enforce token budget (drop oldest 10-Qs first, then oldest 10-Ks only if > max_total_tokens)
    while sum(d.est_tokens for d in docs) > max_total_tokens and len(docs) > 2:
        q_indices = [i for i, d in enumerate(docs) if d.form == "10-Q"]
        if q_indices:
            docs.pop(q_indices[0])
        else:
            docs.pop(0)

    if write_manifest:
        meta_path.write_text(
            json.dumps(
                {
                    "ticker": ticker_upper,
                    "cik": cik,
                    "company_name": company_name,
                    "filings": [asdict(d) for d in docs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return cik, company_name, docs


def reclean_cached_filings(
    ticker: str,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[FilingDoc]:
    """Re-download raw SEC HTML and re-clean with fixed iXBRL rules for all filings of `ticker`."""
    ticker_upper = ticker.strip().upper()
    manifest_path = FILINGS_DIR / ticker_upper / "manifest.json"
    showcase_path = SHOWCASE_DIR / f"{ticker_upper}.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        company_name = manifest.get("company_name", ticker_upper)
        cik = manifest.get("cik", "")
        raw_filings = manifest.get("filings", [])
    elif showcase_path.exists():
        showcase = json.loads(showcase_path.read_text(encoding="utf-8"))
        company_name = showcase.get("company_name", ticker_upper)
        cik = showcase.get("cik", "")
        raw_filings = showcase.get("filings", [])
    else:
        _, _, docs = fetch_company_filings(ticker_upper, force_refresh=True, progress_cb=progress_cb)
        return docs

    docs: list[FilingDoc] = []
    with httpx.Client(headers=_headers(), timeout=45.0, follow_redirects=True) as client:
        for idx, fm in enumerate(raw_filings, 1):
            doc_id = fm["doc_id"]
            file_ticker = (fm.get("ticker") or (doc_id.split("_")[0] if "_" in doc_id else ticker_upper)).upper()
            t_dir = FILINGS_DIR / file_ticker
            t_dir.mkdir(parents=True, exist_ok=True)
            txt_file = t_dir / f"{doc_id}.txt"
            sec_url = fm["sec_url"]

            if progress_cb:
                progress_cb(f"[{idx}/{len(raw_filings)}] Re-downloading & cleaning {doc_id} from SEC EDGAR...")
            time.sleep(0.2)
            resp = client.get(sec_url)
            resp.raise_for_status()
            cleaned = clean_sec_html(resp.text)
            txt_file.write_text(cleaned, encoding="utf-8")

            form = fm.get("form", "10-K")
            fdate = fm.get("filing_date", "")
            rdate = fm.get("report_date") or fdate
            year = int(fm.get("year") or int(rdate[:4]))
            chars = len(cleaned)
            est_tokens = int(chars / CHARS_PER_TOKEN)
            period_label = compute_period_label(form, fdate, rdate, year)

            docs.append(
                FilingDoc(
                    doc_id=doc_id,
                    ticker=file_ticker,
                    company_name=fm.get("company_name") or company_name,
                    cik=fm.get("cik") or cik,
                    form=form,
                    filing_date=fdate,
                    report_date=rdate,
                    year=year,
                    accession_number=fm.get("accession_number", ""),
                    primary_document=fm.get("primary_document", sec_url.rsplit("/", 1)[-1]),
                    sec_url=sec_url,
                    text_path=str(txt_file),
                    chars=chars,
                    est_tokens=est_tokens,
                    period_label=period_label,
                )
            )

    if manifest_path.exists():
        manifest_path.write_text(
            json.dumps(
                {
                    "ticker": ticker_upper,
                    "cik": cik,
                    "company_name": company_name,
                    "filings": [asdict(d) for d in docs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return docs


def format_document_header(doc_meta: dict[str, Any], is_sector_audit: bool = False) -> str:
    """Build canonical document separator header shared across `load_corpus_text` and `ensure_local_corpus`."""
    if is_sector_audit:
        return (
            f"\n================================================================================\n"
            f"DOCUMENT_START | DOC_ID: {doc_meta['doc_id']} | TICKER: {doc_meta['ticker']} | "
            f"COMPANY: {doc_meta['company_name']} | FORM: {doc_meta['form']} | "
            f"FISCAL_YEAR: {doc_meta['year']} | FILED: {doc_meta['filing_date']} | REPORT_DATE: {doc_meta['report_date']}\n"
            f"SEC_URL: {doc_meta['sec_url']}\n"
            f"================================================================================\n"
        )
    return (
        f"\n================================================================================\n"
        f"DOCUMENT_START | DOC_ID: {doc_meta['doc_id']} | FORM: {doc_meta['form']} | "
        f"FISCAL_YEAR: {doc_meta['year']} | FILED: {doc_meta['filing_date']} | REPORT_DATE: {doc_meta['report_date']}\n"
        f"SEC_URL: {doc_meta['sec_url']}\n"
        f"================================================================================\n"
    )


def load_corpus_text(
    docs: list[FilingDoc],
    is_sector_audit: bool = False,
) -> tuple[str, dict[str, str]]:
    """Build the single concatenated corpus string for 1-shot Savant Contextmaxxing.

    Returns (full_corpus_prompt_text, {doc_id: raw_text}).
    """
    parts: list[str] = []
    raw_map: dict[str, str] = {}
    for d in docs:
        text = Path(d.text_path).read_text(encoding="utf-8")
        raw_map[d.doc_id] = text
        header = format_document_header(asdict(d), is_sector_audit=is_sector_audit)
        parts.append(header + text)
    return "\n".join(parts), raw_map


def ensure_local_corpus(
    audit_id: str,
    showcase_payload: dict[str, Any] | None = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    *,
    force_reclean: bool = False,
) -> tuple[str, dict[str, str], dict[str, dict[str, Any]]]:
    """Ensure every SEC filing in `audit_id` exists on local disk (auto-downloading from SEC EDGAR if missing).

    Returns (corpus_text, raw_map, doc_meta_map) with headers identical to `load_corpus_text` for prompt caching.
    """
    audit_upper = audit_id.strip().upper()
    payload = showcase_payload

    if payload is None:
        showcase_path = SHOWCASE_DIR / f"{audit_upper}.json"
        manifest_path = FILINGS_DIR / audit_upper / "manifest.json"
        if showcase_path.exists():
            payload = json.loads(showcase_path.read_text(encoding="utf-8"))
        elif manifest_path.exists():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(
                f"No saved showcase or manifest found for '{audit_upper}'."
            )

    is_sector_audit = bool(payload.get("is_sector_audit", False))
    default_company = payload.get("company_name", audit_upper)
    cohort_name_map = {
        c["ticker"].upper(): c.get("company_name", c["ticker"])
        for c in payload.get("cohort_companies", [])
        if isinstance(c, dict) and c.get("ticker")
    }
    filings_list = payload.get("filings", [])

    parts: list[str] = []
    raw_map: dict[str, str] = {}
    doc_meta_map: dict[str, dict[str, Any]] = {}

    client: httpx.Client | None = None
    try:
        for idx, fm in enumerate(filings_list, 1):
            doc_id = fm["doc_id"]
            if fm.get("ticker"):
                file_ticker = str(fm["ticker"]).strip().upper()
            elif is_sector_audit and "_" in doc_id:
                file_ticker = doc_id.split("_", 1)[0].upper()
            else:
                file_ticker = str(payload.get("ticker") or audit_upper).strip().upper()

            t_dir = FILINGS_DIR / file_ticker
            t_dir.mkdir(parents=True, exist_ok=True)
            txt_path = t_dir / f"{doc_id}.txt"

            if not force_reclean and txt_path.exists() and txt_path.stat().st_size > 1000:
                text = txt_path.read_text(encoding="utf-8")
            else:
                sec_url = fm.get("sec_url", "")
                if not sec_url:
                    raise FileNotFoundError(
                        f"Missing cached filing {txt_path} and no sec_url available for {doc_id}."
                    )
                if client is None:
                    client = httpx.Client(headers=_headers(), timeout=45.0, follow_redirects=True)
                if progress_cb:
                    action = "Re-cleaning" if force_reclean else "Auto-hydrating"
                    progress_cb(f"[{idx}/{len(filings_list)}] {action} {doc_id} from SEC EDGAR...")
                time.sleep(0.2)  # Polite SEC EDGAR rate limit
                resp = client.get(sec_url)
                resp.raise_for_status()
                text = clean_sec_html(resp.text)
                txt_path.write_text(text, encoding="utf-8")

            form = fm.get("form", "10-K")
            fdate = fm.get("filing_date", "")
            rdate = fm.get("report_date") or fdate
            year = int(fm.get("year") or int(rdate[:4]))
            company_name = (
                fm.get("company_name")
                or cohort_name_map.get(file_ticker)
                or (file_ticker if is_sector_audit else default_company)
            )
            period_label = fm.get("period_label") or compute_period_label(form, fdate, rdate, year)

            meta = {
                **fm,
                "doc_id": doc_id,
                "ticker": file_ticker,
                "company_name": company_name,
                "form": form,
                "filing_date": fdate,
                "report_date": rdate,
                "year": year,
                "period_label": period_label,
                "text_path": str(txt_path),
                "chars": len(text),
                "est_tokens": int(len(text) / CHARS_PER_TOKEN),
            }
            raw_map[doc_id] = text
            doc_meta_map[doc_id] = meta
            parts.append(format_document_header(meta, is_sector_audit=is_sector_audit) + text)
    finally:
        if client is not None:
            client.close()

    return "\n".join(parts), raw_map, doc_meta_map
