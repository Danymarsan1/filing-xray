"""Programmatic quote verifier: exact O(N) character-index mapping & strict numeric anti-hallucination."""

from __future__ import annotations

import re
from typing import Any

_TRANS_TABLE = str.maketrans(
    {
        **{ord(c): ord(c.lower()) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
        0x2018: ord("'"),
        0x2019: ord("'"),
        0x2013: ord("-"),
        0x2014: ord("-"),
        0x2212: ord("-"),
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9%$.,'-]+")
_NUMERIC_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")
_SCALE_WORDS = {"thousand", "million", "billion", "trillion"}


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize text in O(N) while returning `index_map` where `index_map[i]` is the exact char index in `text`."""
    if not text:
        return "", []

    # 1-to-1 translation guarantees len(translated) == len(text) for all Unicode inputs
    translated = text.translate(_TRANS_TABLE)
    parts: list[str] = []
    index_map: list[int] = []
    prev_end = 0

    for m in _TOKEN_RE.finditer(translated):
        start, end = m.span()
        if parts:
            parts.append(" ")
            index_map.append(prev_end)
        parts.append(m.group(0))
        index_map.extend(range(start, end))
        prev_end = end

    return "".join(parts), index_map


def _normalize(text: str) -> str:
    return _normalize_with_map(text)[0]


def _strip_inline_toc(
    norm_text: str,
    index_map: list[int],
    include_page_nums: bool = False,
) -> tuple[str, list[int]]:
    """Strip inline 'table of contents' page-break artifacts while keeping exact `index_map` offsets."""
    if "table of contents" not in norm_text:
        return norm_text, index_map

    if include_page_nums:
        pat = re.compile(r"\s*(?:(?:\b\d{1,3}\s+)?\btable of contents\b(?:\s+\d{1,3}\b)?\s*)+")
    else:
        pat = re.compile(r"\s*(?:\btable of contents\b\s*)+")

    out_parts: list[str] = []
    out_map: list[int] = []
    cursor = 0
    n = len(norm_text)

    for m in pat.finditer(norm_text):
        s, e = m.span()
        if s > cursor:
            out_parts.append(norm_text[cursor:s])
            out_map.extend(index_map[cursor:s])
        if s > 0 and e < n:
            out_parts.append(" ")
            out_map.append(index_map[s])
        cursor = e

    if cursor < n:
        out_parts.append(norm_text[cursor:])
        out_map.extend(index_map[cursor:])

    return "".join(out_parts), out_map


def _extract_numeric_tokens(norm_str: str) -> list[str]:
    compact = re.sub(r"\$\s+(?=\d)", "$", norm_str)
    compact = re.sub(r"(?<=\d)\s+%", "%", compact)
    return _NUMERIC_RE.findall(compact)


def _passes_numeric_guardrail(norm_quote: str, norm_window: str) -> bool:
    """Require 100% of numeric/dollar/percent tokens (and magnitude scale words) in quote to exist in local window."""
    quote_nums = _extract_numeric_tokens(norm_quote)
    if quote_nums:
        window_nums = set(_extract_numeric_tokens(norm_window))
        if not all(nt in window_nums for nt in quote_nums):
            return False

    q_tokens = {w.strip(".,'-") for w in norm_quote.split()}
    q_scales = q_tokens & _SCALE_WORDS
    if q_scales:
        w_tokens = {w.strip(".,'-") for w in norm_window.split()}
        if not q_scales.issubset(w_tokens):
            return False

    return True


def _clean_words(norm_str: str) -> list[str]:
    return [w.strip(".,'-") for w in norm_str.split() if len(w.strip(".,'-")) >= 2]


def _word_recall(q_words: list[str], norm_window: str) -> float:
    if not q_words:
        return 0.0
    win_set = set(_clean_words(norm_window))
    hits = sum(1 for w in q_words if w in win_set)
    return hits / len(q_words)


def _build_match_result(
    raw_text: str,
    raw_start: int,
    raw_end: int,
    match_type: str,
) -> dict[str, Any]:
    raw_start = max(0, min(len(raw_text), raw_start))
    raw_end = max(raw_start, min(len(raw_text), raw_end))
    matched_excerpt = raw_text[raw_start:raw_end]
    context_before = raw_text[max(0, raw_start - 180) : raw_start].replace("\n", " ")
    context_after = raw_text[raw_end : min(len(raw_text), raw_end + 180)].replace("\n", " ")
    context = (context_before + matched_excerpt + context_after).replace("\n", " ")
    return {
        "verified": True,
        "match_type": match_type,
        "char_offset": raw_start,
        "matched_excerpt": matched_excerpt,
        "context_before": context_before,
        "context_after": context_after,
        "context": context,
    }


def _not_verified(reason: str) -> dict[str, Any]:
    return {
        "verified": False,
        "match_type": reason,
        "char_offset": -1,
        "matched_excerpt": "",
        "context_before": "",
        "context_after": "",
        "context": "",
    }


def verify_quote_in_text(quote: str, raw_text: str) -> dict[str, Any]:
    """Verify whether `quote` appears verbatim (or near-verbatim with 100% numeric match) in `raw_text`."""
    q = (quote or "").strip().strip('"').strip("'").strip("\u201c\u201d\u2018\u2019")
    # Strip purely leading/trailing ellipsis while keeping interior ellipsis intact for Step 3
    q = re.sub(r"^(?:\.{3,}|…)\s*|\s*(?:\.{3,}|…)$", "", q).strip()
    if len(q) < 12 or not raw_text:
        return _not_verified("too_short")

    # 1. Exact substring match
    idx = raw_text.find(q)
    if idx != -1:
        return _build_match_result(raw_text, idx, idx + len(q), "exact")

    # 2. Case-insensitive & whitespace/punctuation normalized match with exact index map
    norm_q, _ = _normalize_with_map(q)
    if len(norm_q) < 12:
        return _not_verified("too_short")

    norm_raw, raw_map_idx = _normalize_with_map(raw_text)
    nidx = norm_raw.find(norm_q)
    if nidx != -1:
        raw_start = raw_map_idx[nidx]
        raw_end = raw_map_idx[nidx + len(norm_q) - 1] + 1
        return _build_match_result(raw_text, raw_start, raw_end, "normalized")

    # Prepare optional TOC-stripped normalized views for legacy page-break headers mid-sentence
    search_views: list[tuple[str, list[int]]] = [(norm_raw, raw_map_idx)]
    if "table of contents" in norm_raw:
        toc1_norm, toc1_map = _strip_inline_toc(norm_raw, raw_map_idx, include_page_nums=False)
        nidx_toc1 = toc1_norm.find(norm_q)
        if nidx_toc1 != -1:
            raw_start = toc1_map[nidx_toc1]
            raw_end = toc1_map[nidx_toc1 + len(norm_q) - 1] + 1
            return _build_match_result(raw_text, raw_start, raw_end, "normalized")

        toc2_norm, toc2_map = _strip_inline_toc(norm_raw, raw_map_idx, include_page_nums=True)
        nidx_toc2 = toc2_norm.find(norm_q)
        if nidx_toc2 != -1:
            raw_start = toc2_map[nidx_toc2]
            raw_end = toc2_map[nidx_toc2 + len(norm_q) - 1] + 1
            return _build_match_result(raw_text, raw_start, raw_end, "normalized")
        search_views.append((toc2_norm, toc2_map))

    # 3. Interior ellipsis ("...") verification: all segments in sequential order within <=900 chars + 100% numeric check
    if "..." in q or "…" in q:
        raw_parts = [s.strip() for s in re.split(r"\.{3,}|…", q) if s.strip()]
        seg_norms = [_normalize_with_map(s)[0] for s in raw_parts]
        seg_norms = [s for s in seg_norms if s]
        if len(seg_norms) >= 2 and any(len(s) >= 18 for s in seg_norms):
            first_seg = seg_norms[0]
            for s_norm, s_map in search_views:
                search_from = 0
                while True:
                    first_idx = s_norm.find(first_seg, search_from)
                    if first_idx == -1:
                        break
                    search_from = first_idx + 1
                    cur = first_idx + len(first_seg)
                    ok = True
                    last_end_norm = cur
                    for seg in seg_norms[1:]:
                        nxt = s_norm.find(seg, cur)
                        if nxt == -1:
                            ok = False
                            break
                        cur = nxt + len(seg)
                        last_end_norm = cur
                    if not ok:
                        continue
                    raw_start = s_map[first_idx]
                    raw_end = s_map[last_end_norm - 1] + 1
                    if 0 < (raw_end - raw_start) <= 900:
                        norm_win = s_norm[first_idx:last_end_norm]
                        if _passes_numeric_guardrail(norm_q, norm_win):
                            return _build_match_result(raw_text, raw_start, raw_end, "ellipsis_segments")

    # 4. Near-verbatim match: requires leading + trailing anchors, >=82% word recall in <=900 chars, AND 100% numeric match
    q_words = _clean_words(norm_q)
    if len(norm_q) >= 36 and len(q_words) >= 6:
        lead_len = min(30, max(18, len(norm_q) // 4))
        lead_slice = norm_q[:lead_len]
        tail_slice = norm_q[-lead_len:]

        for s_norm, s_map in search_views:
            # 4a. Exact leading + trailing anchor slices
            pos = 0
            checked = 0
            while checked < 8:
                l_idx = s_norm.find(lead_slice, pos)
                if l_idx == -1:
                    break
                pos = l_idx + 1
                checked += 1
                min_tail_start = l_idx + max(1, len(norm_q) // 2 - 40)
                max_tail_end = min(len(s_norm), l_idx + len(norm_q) + 450)
                t_idx = s_norm.find(tail_slice, min_tail_start, max_tail_end)
                if t_idx == -1:
                    continue
                end_norm = t_idx + len(tail_slice)
                raw_start = s_map[l_idx]
                raw_end = s_map[end_norm - 1] + 1
                if 0 < (raw_end - raw_start) <= 900:
                    norm_win = s_norm[l_idx:end_norm]
                    if _passes_numeric_guardrail(norm_q, norm_win) and _word_recall(q_words, norm_win) >= 0.82:
                        return _build_match_result(raw_text, raw_start, raw_end, "near_verbatim")

            # 4b. Seeded local window (>=82% word recall + leading & trailing boundary words + 100% numeric match)
            head_anchors = set(q_words[:3])
            tail_anchors = set(q_words[-3:])
            offsets = sorted({0, len(norm_q) // 3, (2 * len(norm_q)) // 3, max(0, len(norm_q) - 24)})
            for off in offsets:
                seed = norm_q[off : off + 24]
                if len(seed) < 20:
                    continue
                s_pos = 0
                hits = 0
                while hits < 5:
                    m_idx = s_norm.find(seed, s_pos)
                    if m_idx == -1:
                        break
                    s_pos = m_idx + 1
                    hits += 1

                    w_start = max(0, m_idx - off - 25)
                    w_end = min(len(s_norm), m_idx + (len(norm_q) - off) + 45)
                    sub = s_norm[w_start:w_end]

                    # Tighten window boundaries to first head-anchor word and last tail-anchor word
                    first_rel = None
                    last_rel = None
                    for wm in _TOKEN_RE.finditer(sub):
                        tok_clean = wm.group(0).strip(".,'-")
                        if first_rel is None and tok_clean in head_anchors:
                            first_rel = wm.start()
                        if tok_clean in tail_anchors:
                            last_rel = wm.end()

                    if first_rel is None or last_rel is None or last_rel <= first_rel:
                        continue

                    tight_start = w_start + first_rel
                    tight_end = w_start + last_rel
                    raw_start = s_map[tight_start]
                    raw_end = s_map[tight_end - 1] + 1
                    if 0 < (raw_end - raw_start) <= 900:
                        norm_win = s_norm[tight_start:tight_end]
                        if _passes_numeric_guardrail(norm_q, norm_win) and _word_recall(q_words, norm_win) >= 0.82:
                            return _build_match_result(raw_text, raw_start, raw_end, "near_verbatim")

    return _not_verified("not_found")


def verify_audit_report(
    report: dict[str, Any],
    raw_map: dict[str, str],
    doc_meta_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Annotate every evidence quote in `report['findings']` with programmatic verification status."""
    total_quotes = 0
    verified_quotes = 0
    exact_or_normalized_quotes = 0

    for finding in report.get("findings", []):
        f_verified = 0
        f_total = 0
        for ev in finding.get("evidence", []):
            total_quotes += 1
            f_total += 1
            doc_id = ev.get("doc_id", "")
            quote = ev.get("quote", "")
            ev_ticker = str(ev.get("ticker", "")).strip().upper()

            orig_doc_id = doc_id
            orig_ticker = ev_ticker or (orig_doc_id.split("_", 1)[0].upper() if "_" in orig_doc_id else "")

            raw_text = raw_map.get(doc_id, "")
            # Fallback: if model wrote slightly different doc_id, match by ticker + year
            if not raw_text and ev.get("year"):
                yr = str(ev["year"])
                for k, v in raw_map.items():
                    if yr in k and "10-K" in k and (not ev_ticker or k.startswith(ev_ticker + "_")):
                        raw_text = v
                        doc_id = k
                        ev["doc_id"] = k
                        break

            res = verify_quote_in_text(quote, raw_text)

            # If not found in cited doc, check same-ticker filings first, then remaining filings
            if not res["verified"]:
                ordered_candidates = sorted(
                    raw_map.items(),
                    key=lambda kv: (0 if (ev_ticker and kv[0].startswith(ev_ticker + "_")) else 1, kv[0]),
                )
                for alt_id, alt_text in ordered_candidates:
                    if alt_id == doc_id:
                        continue
                    alt_res = verify_quote_in_text(quote, alt_text)
                    if alt_res["verified"]:
                        res = alt_res
                        doc_id = alt_id
                        ev["doc_id"] = alt_id
                        break

            ev["verified"] = res["verified"]
            ev["match_type"] = res["match_type"]
            ev["char_offset"] = res["char_offset"]
            ev["matched_excerpt"] = res["matched_excerpt"]
            ev["context_before"] = res["context_before"]
            ev["context_after"] = res["context_after"]
            ev["context_snippet"] = res["context"]

            if doc_id in doc_meta_map:
                meta = doc_meta_map[doc_id]
                ev["sec_url"] = meta.get("sec_url", "")
                ev["filing_date"] = meta.get("filing_date", ev.get("filing_date", ""))
                ev["form"] = meta.get("form", "10-K")
                if meta.get("ticker"):
                    ev["ticker"] = meta["ticker"]
                if meta.get("period_label"):
                    ev["period_label"] = meta["period_label"]

            actual_ticker = str(ev.get("ticker", "")).strip().upper()
            if res["verified"] and orig_ticker and actual_ticker and orig_ticker != actual_ticker:
                ev["reassigned_from_ticker"] = orig_ticker
                ev["interpretation"] = re.sub(
                    rf"\b{re.escape(orig_ticker)}\b",
                    actual_ticker,
                    str(ev.get("interpretation", "")),
                )

            if res["verified"]:
                verified_quotes += 1
                f_verified += 1
                if res["match_type"] in ("exact", "normalized"):
                    exact_or_normalized_quotes += 1

        finding["verified_count"] = f_verified
        finding["total_evidence"] = f_total
        finding["fully_verified"] = f_total > 0 and f_verified == f_total

        # Reconcile finding-level ticker attribution strictly with verified SEC evidence
        verified_tickers: list[str] = []
        reassignments: dict[str, str] = {}
        for ev in finding.get("evidence", []):
            vt = str(ev.get("ticker", "")).strip().upper()
            if vt and vt not in verified_tickers:
                verified_tickers.append(vt)
            wrong_t = str(ev.get("reassigned_from_ticker", "")).strip().upper()
            if wrong_t and vt and wrong_t != vt:
                reassignments[wrong_t] = vt
        if verified_tickers:
            finding["tickers_involved"] = verified_tickers
        for wrong_t, right_t in reassignments.items():
            if wrong_t not in verified_tickers:
                for field_name in ("title", "summary", "rag_miss_reason", "rag_128k_reason"):
                    if finding.get(field_name):
                        finding[field_name] = re.sub(
                            rf"\b{re.escape(wrong_t)}\b",
                            right_t,
                            str(finding[field_name]),
                        )

    verification_rate = round((verified_quotes / total_quotes) * 100, 1) if total_quotes else 0.0
    exact_or_norm_rate = (
        round((exact_or_normalized_quotes / total_quotes) * 100, 1) if total_quotes else 0.0
    )
    report["verification_stats"] = {
        "total_quotes": total_quotes,
        "verified_quotes": verified_quotes,
        "exact_or_normalized_quotes": exact_or_normalized_quotes,
        "exact_or_normalized_rate_pct": exact_or_norm_rate,
        "verification_rate_pct": verification_rate,
    }
    return report
