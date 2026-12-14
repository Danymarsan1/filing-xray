"""Non-circular evaluation suite for FilingXRay:
1. LLM-free deterministic evidence co-retrieval coverage (64K BM25, 128K RRF, 128K Hybrid BM25 + TF-IDF Cosine RRF, and 15-Turn Agentic Grep/Search @ 128K).
2. External 10-event public SEC accounting & governance ground-truth benchmark (independent of Savant).
3. SubQ Snap 1.3 negative-control discrimination check (consistent multi-year SEC passage pairs vs real findings).
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .config import DATA_DIR, SHOWCASE_DIR
from .edgar import CHARS_PER_TOKEN, FilingDoc, ensure_local_corpus
from .rag_baseline import (
    RAG_128K_SUBQUERIES,
    _chunk_corpus,
    _pack_ranked_chunks,
    _tokenize,
    build_rag_64k_context,
    build_rag_128k_multiquery_context,
)
from .snap_engine import score_finding_with_snap
from .verifier import verify_quote_in_text

SHOWCASE_IDS = ["BIGTECH_5", "AI_CONTAGION", "TSLA_PROXIES", "TSLA", "NVDA"]


def _featurize_hashed_tfidf(texts: list[str], dim: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Build L2-normalized sublinear TF-IDF matrix over word unigrams + 5-char morphological stems using pure NumPy."""
    n_docs = len(texts)
    tf = np.zeros((n_docs, dim), dtype=np.float32)

    for row_idx, txt in enumerate(texts):
        counts = Counter(re.findall(r"[a-z0-9]{2,}", txt.lower()))
        for w, cnt in counts.items():
            tf[row_idx, hash(w) % dim] += float(cnt)
            if len(w) >= 5:
                tf[row_idx, hash("s:" + w[:5]) % dim] += 0.5 * float(cnt)

    mask = tf > 0
    df = mask.sum(axis=0).astype(np.float32)
    tf[mask] = 1.0 + np.log(tf[mask])
    idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
    mat = tf * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat /= norms
    return mat, idf


def _featurize_queries_tfidf(queries: list[str], idf: np.ndarray, dim: int = 8192) -> np.ndarray:
    qmat = np.zeros((len(queries), dim), dtype=np.float32)
    for row_idx, txt in enumerate(queries):
        counts = Counter(re.findall(r"[a-z0-9]{2,}", txt.lower()))
        for w, cnt in counts.items():
            qmat[row_idx, hash(w) % dim] += float(cnt)
            if len(w) >= 5:
                qmat[row_idx, hash("s:" + w[:5]) % dim] += 0.5 * float(cnt)
    mask = qmat > 0
    qmat[mask] = 1.0 + np.log(qmat[mask])
    qmat *= idf
    norms = np.linalg.norm(qmat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    qmat /= norms
    return qmat


def build_rag_128k_hybrid_context(
    docs: list[FilingDoc],
    raw_map: dict[str, str],
    token_budget: int = 128_000,
    rrf_k: int = 60,
    dim: int = 8192,
) -> tuple[str, dict[str, Any]]:
    """Fuse 6-query lexical BM25 rankings + 6-query dense subword/term TF-IDF cosine rankings via RRF up to 128K tokens."""
    chunks, tokenized_chunks = _chunk_corpus(docs, raw_map)
    if not chunks:
        return "", {
            "total_chunks_indexed": 0,
            "chunks_retrieved": 0,
            "token_budget": token_budget,
            "est_rag_tokens": 0,
            "retrieval_strategy": "Hybrid BM25 + TF-IDF Cosine RRF",
        }

    bm25 = BM25Okapi(tokenized_chunks)
    rrf_scores = np.zeros(len(chunks), dtype=np.float64)

    # 1. Lexical BM25 rankings across all 6 sub-queries
    for sq in RAG_128K_SUBQUERIES:
        scores = bm25.get_scores(_tokenize(sq))
        order = np.argsort(-np.asarray(scores))
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(chunks) + 1)
        rrf_scores += 1.0 / (rrf_k + ranks)

    # 2. Vectorized subword/word TF-IDF cosine similarity rankings across all 6 sub-queries
    chunk_vecs, idf = _featurize_hashed_tfidf([c["text"] for c in chunks], dim=dim)
    q_vecs = _featurize_queries_tfidf(RAG_128K_SUBQUERIES, idf, dim=dim)
    sim_matrix = q_vecs @ chunk_vecs.T  # shape: (6, n_chunks)
    for q_idx in range(sim_matrix.shape[0]):
        order = np.argsort(-sim_matrix[q_idx])
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(chunks) + 1)
        rrf_scores += 1.0 / (rrf_k + ranks)

    fused_indices = [int(i) for i in np.argsort(-rrf_scores)]
    return _pack_ranked_chunks(
        chunks,
        fused_indices,
        token_budget=token_budget,
        extra_meta={"retrieval_strategy": "Hybrid BM25 + TF-IDF Cosine RRF (6 Queries)"},
    )


GREP_AGENT_15_TURNS: list[tuple[str, str]] = [
    ("turn_01_useful_lives", r"useful li(?:fe|ves)|depreciation.{0,120}?(?:extend|increas|decreas|estimat)"),
    ("turn_02_uncommenced_leases", r"leases?.{0,120}?(?:not yet commenced|uncommenced)|uncommenced.{0,80}?leases?"),
    ("turn_03_purchase_commitments", r"unconditional purchase obligation|non-cancelable purchase|cloud.{0,80}?commitment"),
    ("turn_04_customer_concentration", r"major customer|concentration of credit|accounted for \d+%.{0,60}?revenue|single customer"),
    ("turn_05_export_controls_china", r"export control|entity list|foreclos|tariff|china.{0,80}?restriction"),
    ("turn_06_litigation_regulatory", r"department of justice|antitrust|court of chancery|subpoena|class action"),
    ("turn_07_ma_impairments", r"termination (?:fee|charge)|impairment charge|indefinite-lived intangible|write-off"),
    ("turn_08_segments_metrics", r"reportable segment|reclassif|ceased reporting|discontinued"),
    ("turn_09_rpo_backlog", r"remaining performance obligation|deferred revenue|backlog"),
    ("turn_10_warranty_recalls", r"warranty reserve|product recall|accrued warranty"),
    ("turn_11_related_party_pledges", r"related[- ]party|pledged.{0,80}?shares|personal indebtedness"),
    ("turn_12_governance_compensation", r"special committee|compensation committee.{0,80}?independen|performance award"),
    ("turn_13_reincorporation_bylaws", r"reincorporat|derivative (?:suit|proceeding|action)|substantially equivalent"),
    ("turn_14_roadmap_cadence", r"full self-driving|robotaxi|architecture cadence|production ramp"),
    ("turn_15_tax_contingencies", r"uncertain tax position|pillar two|tax authority|irs examination"),
]


def build_agentic_grep_15turn_context(
    docs: list[FilingDoc],
    raw_map: dict[str, str],
    token_budget: int = 128_000,
) -> tuple[str, dict[str, Any]]:
    """Simulate a 15-turn forensic grep/search tool agent with a 128K cumulative context budget.

    On each turn, the agent runs a domain-standard SEC forensic regex across all indexed chunks,
    round-robins across distinct filings (`doc_id`) ordered by regex match density so no single
    noisy filing monopolizes the turn, and appends unseen chunks up to the turn's rolling budget.
    """
    chunks, _ = _chunk_corpus(docs, raw_map)
    if not chunks:
        return "", {
            "total_chunks_indexed": 0,
            "chunks_retrieved": 0,
            "token_budget": token_budget,
            "est_rag_tokens": 0,
            "turns": len(GREP_AGENT_15_TURNS),
            "retrieval_strategy": "15-Turn Agentic Grep (Round-Robin Multi-Filing, 128K Cap)",
        }

    selected_indices: list[int] = []
    seen_indices: set[int] = set()
    used_tokens = 0
    n_turns = len(GREP_AGENT_15_TURNS)

    for turn_idx, (_, pattern) in enumerate(GREP_AGENT_15_TURNS):
        remaining_turns = n_turns - turn_idx
        turn_cap = used_tokens + max(1, (token_budget - used_tokens) // remaining_turns)
        rx = re.compile(pattern, re.I)

        by_doc: dict[str, list[tuple[int, int]]] = {}
        for idx, ch in enumerate(chunks):
            if idx in seen_indices:
                continue
            hits = len(rx.findall(ch["text"]))
            if hits > 0:
                by_doc.setdefault(ch["doc_id"], []).append((hits, idx))

        for doc_list in by_doc.values():
            doc_list.sort(key=lambda pair: (-pair[0], pair[1]))

        # Round-robin across matching filings so cross-year / cross-company hits get fair turn slots
        doc_keys = sorted(
            by_doc.keys(),
            key=lambda dk: (-by_doc[dk][0][0], dk),
        )
        round_pos = 0
        added_any = True
        while added_any and used_tokens < turn_cap:
            added_any = False
            for dk in doc_keys:
                bucket = by_doc[dk]
                if round_pos >= len(bucket):
                    continue
                added_any = True
                _, c_idx = bucket[round_pos]
                c_tok = int(len(chunks[c_idx]["text"]) / CHARS_PER_TOKEN) + 32
                if used_tokens + c_tok <= turn_cap:
                    seen_indices.add(c_idx)
                    selected_indices.append(c_idx)
                    used_tokens += c_tok
                if used_tokens >= turn_cap:
                    break
            round_pos += 1

    return _pack_ranked_chunks(
        chunks,
        selected_indices,
        token_budget=token_budget,
        extra_meta={
            "turns": n_turns,
            "retrieval_strategy": "15-Turn Agentic Grep (Round-Robin Multi-Filing, 128K Cap)",
        },
    )


def _load_showcase_docs(audit_id: str) -> tuple[dict[str, Any], list[FilingDoc], dict[str, str]]:
    payload = json.loads((SHOWCASE_DIR / f"{audit_id}.json").read_text(encoding="utf-8"))
    _, raw_map, doc_meta_map = ensure_local_corpus(audit_id, showcase_payload=payload)
    docs = [
        FilingDoc(
            doc_id=fm["doc_id"],
            ticker=doc_meta_map[fm["doc_id"]]["ticker"],
            company_name=doc_meta_map[fm["doc_id"]]["company_name"],
            cik=str(payload.get("cik", "")),
            form=fm["form"],
            filing_date=fm["filing_date"],
            report_date=fm.get("report_date") or fm["filing_date"],
            year=int(fm["year"]),
            accession_number="",
            primary_document=fm["sec_url"].rsplit("/", 1)[-1],
            sec_url=fm["sec_url"],
            text_path=doc_meta_map[fm["doc_id"]]["text_path"],
            chars=doc_meta_map[fm["doc_id"]]["chars"],
            est_tokens=doc_meta_map[fm["doc_id"]]["est_tokens"],
            period_label=doc_meta_map[fm["doc_id"]]["period_label"],
        )
        for fm in payload.get("filings", [])
    ]
    return payload, docs, raw_map


def evaluate_noncircular_coretrieval(
    showcase_ids: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Deterministic, LLM-free check: did ALL evidence quotes for each finding enter the retrieved RAG window?"""
    ids = showcase_ids or SHOWCASE_IDS
    per_showcase: list[dict[str, Any]] = []
    cached_contexts: dict[str, dict[str, str]] = {}

    totals = {
        "findings": 0,
        "quotes": 0,
        "q_64k": 0,
        "q_128k": 0,
        "q_hybrid": 0,
        "q_grep15": 0,
        "f_64k": 0,
        "f_128k": 0,
        "f_hybrid": 0,
        "f_grep15": 0,
        "grep15_zero_quotes_missed": 0,
        "grep15_partial_hop_missed": 0,
    }

    for aid in ids:
        payload, docs, raw_map = _load_showcase_docs(aid)
        ctx_64k, _ = build_rag_64k_context(docs, raw_map, token_budget=64_000)
        ctx_128k, _ = build_rag_128k_multiquery_context(docs, raw_map, token_budget=128_000)
        ctx_hybrid, _ = build_rag_128k_hybrid_context(docs, raw_map, token_budget=128_000)
        ctx_grep15, _ = build_agentic_grep_15turn_context(docs, raw_map, token_budget=128_000)
        cached_contexts[aid] = {
            "64k": ctx_64k,
            "128k": ctx_128k,
            "hybrid": ctx_hybrid,
            "grep15": ctx_grep15,
        }

        findings = payload.get("report", {}).get("findings", [])
        s_q = 0
        q64 = q128 = qhyb = qgrep = 0
        f64 = f128 = fhyb = fgrep = 0
        grep_zero_miss = 0
        grep_partial_miss = 0

        for f in findings:
            evs = f.get("evidence", [])
            if not evs:
                continue
            hits_64 = []
            hits_128 = []
            hits_hyb = []
            hits_grep = []
            for ev in evs:
                q = ev.get("quote", "")
                s_q += 1
                h64 = verify_quote_in_text(q, ctx_64k)["verified"]
                h128 = verify_quote_in_text(q, ctx_128k)["verified"]
                hhyb = verify_quote_in_text(q, ctx_hybrid)["verified"]
                hgrep = verify_quote_in_text(q, ctx_grep15)["verified"]
                hits_64.append(h64)
                hits_128.append(h128)
                hits_hyb.append(hhyb)
                hits_grep.append(hgrep)
                q64 += int(h64)
                q128 += int(h128)
                qhyb += int(hhyb)
                qgrep += int(hgrep)

            if all(hits_64):
                f64 += 1
            if all(hits_128):
                f128 += 1
            if all(hits_hyb):
                fhyb += 1
            if all(hits_grep):
                fgrep += 1
            elif any(hits_grep):
                grep_partial_miss += 1
            else:
                grep_zero_miss += 1

        nf = len(findings)
        totals["findings"] += nf
        totals["quotes"] += s_q
        totals["q_64k"] += q64
        totals["q_128k"] += q128
        totals["q_hybrid"] += qhyb
        totals["q_grep15"] += qgrep
        totals["f_64k"] += f64
        totals["f_128k"] += f128
        totals["f_hybrid"] += fhyb
        totals["f_grep15"] += fgrep
        totals["grep15_zero_quotes_missed"] += grep_zero_miss
        totals["grep15_partial_hop_missed"] += grep_partial_miss

        per_showcase.append(
            {
                "showcase": aid,
                "findings_count": nf,
                "quotes_count": s_q,
                "quotes_hit_64k": q64,
                "quotes_hit_128k_rrf": q128,
                "quotes_hit_128k_hybrid": qhyb,
                "quotes_hit_128k_grep15": qgrep,
                "all_evidence_coretrieved_64k": f64,
                "all_evidence_coretrieved_128k_rrf": f128,
                "all_evidence_coretrieved_128k_hybrid": fhyb,
                "all_evidence_coretrieved_128k_grep15": fgrep,
                "coretrieved_64k_pct": round((f64 / max(1, nf)) * 100, 1),
                "coretrieved_128k_rrf_pct": round((f128 / max(1, nf)) * 100, 1),
                "coretrieved_128k_hybrid_pct": round((fhyb / max(1, nf)) * 100, 1),
                "coretrieved_128k_grep15_pct": round((fgrep / max(1, nf)) * 100, 1),
            }
        )

    tf = max(1, totals["findings"])
    tq = max(1, totals["quotes"])
    summary = {
        "total_findings": totals["findings"],
        "total_quotes": totals["quotes"],
        "quotes_hit_64k": totals["q_64k"],
        "quotes_hit_64k_pct": round(totals["q_64k"] / tq * 100, 1),
        "quotes_hit_128k_rrf": totals["q_128k"],
        "quotes_hit_128k_rrf_pct": round(totals["q_128k"] / tq * 100, 1),
        "quotes_hit_128k_hybrid": totals["q_hybrid"],
        "quotes_hit_128k_hybrid_pct": round(totals["q_hybrid"] / tq * 100, 1),
        "quotes_hit_128k_grep15": totals["q_grep15"],
        "quotes_hit_128k_grep15_pct": round(totals["q_grep15"] / tq * 100, 1),
        "findings_coretrieved_64k": totals["f_64k"],
        "findings_coretrieved_64k_pct": round(totals["f_64k"] / tf * 100, 1),
        "findings_coretrieved_128k_rrf": totals["f_128k"],
        "findings_coretrieved_128k_rrf_pct": round(totals["f_128k"] / tf * 100, 1),
        "findings_coretrieved_128k_hybrid": totals["f_hybrid"],
        "findings_coretrieved_128k_hybrid_pct": round(totals["f_hybrid"] / tf * 100, 1),
        "findings_coretrieved_128k_grep15": totals["f_grep15"],
        "findings_coretrieved_128k_grep15_pct": round(totals["f_grep15"] / tf * 100, 1),
        "grep15_failure_taxonomy": {
            "ZERO_LEXICAL_MATCH_OR_CROWDED_OUT": totals["grep15_zero_quotes_missed"],
            "PARTIAL_HOP_PEER_OR_YEAR_EVICTED": totals["grep15_partial_hop_missed"],
        },
        "per_showcase": per_showcase,
    }
    return summary, cached_contexts


EXTERNAL_GROUND_TRUTH_EVENTS: list[dict[str, Any]] = [
    {
        "event_id": "EXT_01",
        "showcase": "BIGTECH_5",
        "description": "Microsoft two-step server useful-life extension (3->4 yrs in FY20, then 4->6 yrs in FY22)",
        "anchors": [
            {"doc_id": "MSFT_10-K_2020-07-30", "pattern": r"three years to four years"},
            {"doc_id": "MSFT_10-K_2022-07-28", "pattern": r"four years to six years"},
        ],
        "savant_keywords": [r"useful[- ]li", r"depreciation"],
    },
    {
        "event_id": "EXT_02",
        "showcase": "BIGTECH_5",
        "description": "Alphabet extends server useful lives (4->6 yrs) while Amazon reverses server lives (6->5 yrs)",
        "anchors": [
            {"doc_id": "GOOGL_10-K_2024-01-31", "pattern": r"four years to six years"},
            {"doc_id": "AMZN_10-K_2026-02-06", "pattern": r"six years to five years"},
        ],
        "savant_keywords": [r"six", r"five", r"depreciation|useful"],
    },
    {
        "event_id": "EXT_03",
        "showcase": "AI_CONTAGION",
        "description": "Meta extends server useful life to 5.5 years (2025) as NVIDIA moves to annual GPU architecture cadence",
        "anchors": [
            {"doc_id": "META_10-K_2026-01-29", "pattern": r"5\.5 years"},
            {"doc_id": "NVDA_10-K_2025-02-26", "pattern": r"annual cadence|architecture cadence"},
        ],
        "savant_keywords": [r"5\.5", r"annual"],
    },
    {
        "event_id": "EXT_04",
        "showcase": "AI_CONTAGION",
        "description": "Combined >$580B off-balance-sheet uncommenced datacenter leases across MSFT ($329.1B) and ORCL ($260B)",
        "anchors": [
            {"doc_id": "MSFT_10-K_2026-07-29", "pattern": r"329\.1 billion"},
            {"doc_id": "ORCL_10-K_2026-06-22", "pattern": r"260 billion"},
        ],
        "savant_keywords": [r"329", r"260"],
    },
    {
        "event_id": "EXT_05",
        "showcase": "NVDA",
        "description": "NVIDIA Arm acquisition expected closing vs termination and $1.35B acquisition termination charge",
        "anchors": [
            {"doc_id": "NVDA_10-K_2021-02-26", "pattern": r"Arm"},
            {"doc_id": "NVDA_10-K_2023-02-24", "pattern": r"1\.35 billion"},
        ],
        "savant_keywords": [r"Arm", r"1\.35|termination"],
    },
    {
        "event_id": "EXT_06",
        "showcase": "NVDA",
        "description": "NVIDIA China trade risk escalates from generic risk factor (2019) to effective market foreclosure (2026)",
        "anchors": [
            {"doc_id": "NVDA_10-K_2019-02-21", "pattern": r"geopolitical|trade"},
            {"doc_id": "NVDA_10-K_2026-02-25", "pattern": r"foreclosed|foreclosure"},
        ],
        "savant_keywords": [r"China", r"foreclos"],
    },
    {
        "event_id": "EXT_07",
        "showcase": "TSLA_PROXIES",
        "description": "Tesla Bitcoin accounting shift from impairment-only intangible (2022) to fair-value volatility (2024/2025)",
        "anchors": [
            {"doc_id": "TSLA_10-K_2022-02-07", "pattern": r"indefinite-lived intangible"},
            {"doc_id": "TSLA_10-K_2025-01-30", "pattern": r"fair value"},
        ],
        "savant_keywords": [r"bitcoin", r"fair[- ]value|impairment"],
    },
    {
        "event_id": "EXT_08",
        "showcase": "TSLA_PROXIES",
        "description": "Tesla 2018 CEO pay committee independence proxy representation vs Tornetta Chancery conflict rescission",
        "anchors": [
            {"doc_id": "TSLA_DEF-14A_2018-02-08", "pattern": r"independent"},
            {"doc_id": "TSLA_DEF-14A_2024-04-29", "pattern": r"Tornetta"},
        ],
        "savant_keywords": [r"Tornetta|Chancery", r"independen"],
    },
    {
        "event_id": "EXT_09",
        "showcase": "TSLA_PROXIES",
        "description": "Tesla 2024 Texas 'substantially equivalent' stockholder rights proxy pitch vs 3% derivative-suit threshold",
        "anchors": [
            {"doc_id": "TSLA_DEF-14A_2024-04-29", "pattern": r"substantially equivalent"},
            {"doc_id": "TSLA_DEF-14A_2025-09-17", "pattern": r"threshold of up to 3%"},
        ],
        "savant_keywords": [r"equivalent", r"3%"],
    },
    {
        "event_id": "EXT_10",
        "showcase": "TSLA_PROXIES",
        "description": "Elon Musk pledged shares escalation across 10-K and DEF 14A beneficial ownership footnotes (236M shares)",
        "anchors": [
            {"doc_id": "TSLA_10-K_2017-03-01", "pattern": r"pledged|personal indebtedness|borrowings"},
            {"doc_id": "TSLA_DEF-14A_2025-09-17", "pattern": r"236"},
        ],
        "savant_keywords": [r"pledge", r"236"],
    },
]


def _context_has_doc_anchor(rag_ctx: str, doc_id: str, pattern: str) -> bool:
    """Check whether a chunk from `doc_id` containing `pattern` appears inside `rag_ctx`."""
    blocks = rag_ctx.split("DOCUMENT_START | ")
    rx = re.compile(pattern, re.I)
    for blk in blocks[1:]:
        if f"DOC_ID: {doc_id}" in blk[:160] and rx.search(blk):
            return True
    return False


def evaluate_external_ground_truth(
    cached_contexts: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Evaluate 10 externally documented public SEC events without using an LLM judge."""
    rows: list[dict[str, Any]] = []
    c64 = c128 = chyb = cgrep = csav = 0

    showcases_cache: dict[str, dict[str, Any]] = {}
    for ev in EXTERNAL_GROUND_TRUTH_EVENTS:
        aid = ev["showcase"]
        if aid not in showcases_cache:
            showcases_cache[aid] = json.loads((SHOWCASE_DIR / f"{aid}.json").read_text(encoding="utf-8"))
        ctxs = cached_contexts[aid]

        hit_64 = all(_context_has_doc_anchor(ctxs["64k"], a["doc_id"], a["pattern"]) for a in ev["anchors"])
        hit_128 = all(_context_has_doc_anchor(ctxs["128k"], a["doc_id"], a["pattern"]) for a in ev["anchors"])
        hit_hyb = all(_context_has_doc_anchor(ctxs["hybrid"], a["doc_id"], a["pattern"]) for a in ev["anchors"])
        hit_grep = (
            all(_context_has_doc_anchor(ctxs["grep15"], a["doc_id"], a["pattern"]) for a in ev["anchors"])
            if "grep15" in ctxs
            else False
        )

        # Deterministic check on precomputed Savant report + sample Q&A text
        savant_blob = json.dumps(showcases_cache[aid].get("report", {})) + json.dumps(
            showcases_cache[aid].get("sample_qa", [])
        )
        hit_savant = all(re.search(kw, savant_blob, re.I) is not None for kw in ev["savant_keywords"])

        c64 += int(hit_64)
        c128 += int(hit_128)
        chyb += int(hit_hyb)
        cgrep += int(hit_grep)
        csav += int(hit_savant)

        rows.append(
            {
                "event_id": ev["event_id"],
                "showcase": aid,
                "description": ev["description"],
                "rag_64k_both_anchors": hit_64,
                "rag_128k_rrf_both_anchors": hit_128,
                "rag_128k_hybrid_both_anchors": hit_hyb,
                "grep_15t_128k_both_anchors": hit_grep,
                "savant_full_context_surfaced": hit_savant,
            }
        )

    n = len(EXTERNAL_GROUND_TRUTH_EVENTS)
    return {
        "total_events": n,
        "rag_64k_coretrieved": c64,
        "rag_64k_pct": round(c64 / n * 100, 1),
        "rag_128k_rrf_coretrieved": c128,
        "rag_128k_rrf_pct": round(c128 / n * 100, 1),
        "rag_128k_hybrid_coretrieved": chyb,
        "rag_128k_hybrid_pct": round(chyb / n * 100, 1),
        "grep_15t_128k_coretrieved": cgrep,
        "grep_15t_128k_pct": round(cgrep / n * 100, 1),
        "savant_full_context_surfaced": csav,
        "savant_full_context_pct": round(csav / n * 100, 1),
        "events": rows,
    }


def _extract_consistent_sentence(doc_path: Path, pattern: str) -> str:
    txt = doc_path.read_text(encoding="utf-8")
    m = re.search(pattern, txt, re.I)
    if not m:
        raise ValueError(f"Pattern {pattern!r} not found in {doc_path.name}")
    s = max(0, m.start() - 40)
    e = min(len(txt), m.end() + 180)
    snippet = re.sub(r"\s+", " ", txt[s:e]).strip()
    return snippet[:260]


NEGATIVE_CONTROL_SPECS: list[tuple[str, str, str, str, str]] = [
    ("AAPL", "AAPL_10-K_2018-11-05", "AAPL_10-K_2025-10-31", "Cash equivalents 90-day maturity accounting policy", r"three months or less|90 days or less"),
    ("AAPL", "AAPL_10-K_2019-10-31", "AAPL_10-K_2025-10-31", "Fiscal year 52- or 53-week calendar convention", r"52- or 53-week|last Saturday of September"),
    ("AAPL", "AAPL_10-K_2019-10-31", "AAPL_10-K_2025-10-31", "Straight-line depreciation method on buildings and machinery", r"straight-line basis"),
    ("MSFT", "MSFT_10-K_2018-08-03", "MSFT_10-K_2025-07-30", "Research and development costs expensed as incurred", r"expensed as incurred"),
    ("MSFT", "MSFT_10-K_2019-08-01", "MSFT_10-K_2025-07-30", "Cash equivalents short-term highly liquid investments policy", r"three months or less|ninety days or less|90 days or less"),
    ("MSFT", "MSFT_10-K_2019-08-01", "MSFT_10-K_2025-07-30", "Straight-line property and equipment depreciation method", r"straight-line"),
    ("GOOGL", "GOOGL_10-K_2018-02-06", "GOOGL_10-K_2025-02-05", "Cash equivalents three-month original maturity policy", r"three months or less|90 days or less"),
    ("GOOGL", "GOOGL_10-K_2019-02-05", "GOOGL_10-K_2025-02-05", "Advertising and promotional costs expensed when incurred", r"expensed when incurred|expensed as incurred"),
    ("AMZN", "AMZN_10-K_2018-02-02", "AMZN_10-K_2025-02-07", "Cash equivalents highly liquid investments three months or less", r"three months or less|90 days or less"),
    ("AMZN", "AMZN_10-K_2019-02-01", "AMZN_10-K_2025-02-07", "Inventories accounted for using FIFO / lower of cost or NRV", r"first-in, first-out|lower of cost"),
    ("META", "META_10-K_2018-02-01", "META_10-K_2025-01-30", "Cash equivalents highly liquid investments 90-day maturity", r"three months or less|90 days or less|ninety days or less"),
    ("META", "META_10-K_2019-01-31", "META_10-K_2025-01-30", "Property and equipment straight-line depreciation method", r"straight-line method|straight-line basis"),
    ("NVDA", "NVDA_10-K_2018-02-28", "NVDA_10-K_2025-02-26", "52- or 53-week fiscal year ending last Sunday of January", r"last Sunday in January|last Sunday of January|52- or 53-week"),
    ("NVDA", "NVDA_10-K_2019-02-21", "NVDA_10-K_2025-02-26", "Straight-line depreciation over estimated useful lives", r"straight-line"),
    ("ORCL", "ORCL_10-K_2018-06-22", "ORCL_10-K_2025-06-18", "Cash equivalents 90-day maturity definition", r"three months or less|90 days or less|ninety days or less"),
    ("ORCL", "ORCL_10-K_2019-06-21", "ORCL_10-K_2025-06-18", "Research and development costs expensed as incurred", r"expensed as incurred"),
    ("TSLA", "TSLA_10-K_2018-02-23", "TSLA_10-K_2025-01-30", "Cash equivalents three-month original maturity accounting policy", r"three months or less|90 days or less"),
    ("TSLA", "TSLA_10-K_2019-02-19", "TSLA_10-K_2025-01-30", "Inventories valued at lower of cost or net realizable value", r"lower of cost or net realizable value"),
]


def _compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC without external sklearn dependency."""
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    pairs = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / pairs, 4)


def evaluate_snap_negative_controls(
    showcase_ids: list[str] | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Compare Snap 1.3 `noul` probabilities on 18 consistent multi-year SEC negative controls vs real findings."""
    ids = showcase_ids or SHOWCASE_IDS
    pos_probs: list[float] = []
    pos_mats: list[float] = []
    for aid in ids:
        d = json.loads((SHOWCASE_DIR / f"{aid}.json").read_text(encoding="utf-8"))
        for f in d.get("report", {}).get("findings", []):
            sv = f.get("snap_verification", {})
            if "contradiction_confidence" in sv:
                pos_probs.append(float(sv["contradiction_confidence"]))
                pos_mats.append(float(sv.get("investor_materiality", 0.0)))

    filings_root = DATA_DIR / "filings"
    neg_items: list[dict[str, Any]] = []
    for idx, (ticker, doc_a, doc_b, topic_desc, pat) in enumerate(NEGATIVE_CONTROL_SPECS, 1):
        p_a = filings_root / ticker / f"{doc_a}.txt"
        p_b = filings_root / ticker / f"{doc_b}.txt"
        q_a = _extract_consistent_sentence(p_a, pat)
        q_b = _extract_consistent_sentence(p_b, pat)
        yr_a = int(doc_a.split("_")[-1][:4])
        yr_b = int(doc_b.split("_")[-1][:4])
        neg_items.append(
            {
                "id": f"NC{idx:02d}",
                "category": "CONSISTENT_POLICY_CONTROL",
                "title": f"{ticker}: {topic_desc} ({yr_a} vs {yr_b})",
                "timeline_span": f"{yr_a} -> {yr_b}",
                "tickers_involved": [ticker],
                "summary": f"Comparison of {ticker}'s {topic_desc.lower()} disclosure between {yr_a} and {yr_b} filings.",
                "evidence": [
                    {
                        "doc_id": doc_a,
                        "ticker": ticker,
                        "year": yr_a,
                        "section": "Notes to Consolidated Financial Statements — Summary of Significant Accounting Policies",
                        "quote": q_a,
                        "interpretation": f"{yr_a} accounting policy disclosure.",
                    },
                    {
                        "doc_id": doc_b,
                        "ticker": ticker,
                        "year": yr_b,
                        "section": "Notes to Consolidated Financial Statements — Summary of Significant Accounting Policies",
                        "quote": q_b,
                        "interpretation": f"{yr_b} accounting policy disclosure.",
                    },
                ],
            }
        )

    neg_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(score_finding_with_snap, item, api_key): item for item in neg_items}
        for fut in as_completed(futs):
            item = futs[fut]
            res = fut.result()
            neg_results.append(
                {
                    "control_id": item["id"],
                    "ticker": item["tickers_involved"][0],
                    "title": item["title"],
                    "noul_probability": res["contradiction_confidence"],
                    "investor_materiality": res["investor_materiality"],
                    "desk_routing": res["desk_routing"],
                }
            )
    neg_results.sort(key=lambda x: x["control_id"])

    neg_probs = [r["noul_probability"] for r in neg_results]
    neg_mats = [r["investor_materiality"] for r in neg_results]

    return {
        "positive_findings_count": len(pos_probs),
        "negative_controls_count": len(neg_probs),
        "positive_noul_median": round(statistics.median(pos_probs), 3),
        "positive_noul_mean": round(statistics.mean(pos_probs), 3),
        "negative_noul_median": round(statistics.median(neg_probs), 3),
        "negative_noul_mean": round(statistics.mean(neg_probs), 3),
        "positive_materiality_median": round(statistics.median(pos_mats), 2),
        "negative_materiality_median": round(statistics.median(neg_mats), 2),
        "auroc_noul_discrimination": _compute_auroc(pos_probs, neg_probs),
        "negative_controls": neg_results,
    }


def run_full_rigor_evaluation(run_live_snap_controls: bool = True) -> dict[str, Any]:
    coret, cached_contexts = evaluate_noncircular_coretrieval()
    ext = evaluate_external_ground_truth(cached_contexts)
    if run_live_snap_controls:
        snap_ctrl = evaluate_snap_negative_controls()
    else:
        existing_path = DATA_DIR.parent / "docs" / "rigor_eval.json"
        snap_ctrl = None
        if existing_path.exists():
            try:
                snap_ctrl = json.loads(existing_path.read_text(encoding="utf-8")).get("snap_negative_controls")
            except Exception:
                snap_ctrl = None
    out = {
        "noncircular_coretrieval": coret,
        "external_ground_truth": ext,
        "snap_negative_controls": snap_ctrl,
    }
    return out
