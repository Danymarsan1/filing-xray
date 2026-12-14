"""Command-line interface for FilingXRay."""

from __future__ import annotations

import argparse

import uvicorn

from .pipeline import (
    enrich_audit_with_snap,
    reverify_and_refresh_showcase,
    run_full_audit,
    run_sector_contagion_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="filing-xray",
        description="FilingXRay: 1-Shot Multi-Year & Multi-Company SEC EDGAR Forensic X-Ray powered by SubQ Savant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run a 1-shot full-corpus SEC audit on a US stock ticker")
    p_audit.add_argument("ticker", help="US stock ticker (e.g. TSLA, NVDA, AAPL, META)")
    p_audit.add_argument("--years", type=int, default=10, help="Number of 10-K annual filings (default: 10)")
    p_audit.add_argument("--q-filings", type=int, default=4, help="Number of recent 10-Q filings (default: 4)")
    p_audit.add_argument("--proxies", type=int, default=0, help="Number of DEF 14A annual proxy statements (default: 0)")
    p_audit.add_argument("--id", default=None, help="Optional custom showcase ID (e.g. TSLA_PROXIES)")
    p_audit.add_argument("--title", default=None, help="Optional custom display title")
    p_audit.add_argument("--max-tokens", type=int, default=3_650_000, help="Maximum corpus token budget (default: 3650000)")
    p_audit.add_argument("--no-rag", action="store_true", help="Skip the 2-tier BM25 RAG scaling benchmark")

    p_sector = sub.add_parser(
        "audit-sector",
        help="Run a ~3.5M-token multi-company sector contagion audit in one Savant context window",
    )
    p_sector.add_argument("--id", default="AI_CONTAGION", help="Showcase audit ID (default: AI_CONTAGION)")
    p_sector.add_argument(
        "--sector-name",
        default="AI Infrastructure & Hyperscaler Capex Contagion",
        help="Human-readable sector cohort title",
    )
    p_sector.add_argument(
        "--tickers",
        nargs="+",
        default=["NVDA", "MSFT", "META", "ORCL"],
        help="Cohort tickers to pack into one window (default: NVDA MSFT META ORCL)",
    )
    p_sector.add_argument("--years", type=int, default=10, help="Number of 10-Ks per ticker (default: 10)")
    p_sector.add_argument("--q-filings", type=int, default=2, help="Number of recent 10-Qs per ticker (default: 2)")
    p_sector.add_argument(
        "--max-tokens",
        type=int,
        default=3_650_000,
        help="Target maximum combined tokens under Savant's 4M limit (default: 3650000)",
    )
    p_sector.add_argument("--no-rag", action="store_true", help="Skip the 2-tier BM25 RAG scaling benchmark")

    p_refresh = sub.add_parser(
        "refresh",
        help="Re-clean SEC HTML, re-verify quotes with exact offsets, and optionally run 128K RAG & sample Q&A",
    )
    p_refresh.add_argument("audit_id", help="Saved showcase ID (e.g. TSLA, NVDA, AI_CONTAGION)")
    p_refresh.add_argument("--reclean", action="store_true", help="Re-download & re-clean raw SEC HTML with iXBRL fix")
    p_refresh.add_argument("--rag-128k", action="store_true", help="Re-run 2-tier (64K + 128K RRF) RAG scaling curve")
    p_refresh.add_argument("--sample-qa", action="store_true", help="Generate & verify cached sample Q&A items")

    p_snap = sub.add_parser("enrich-snap", help="Run SubQ Snap 1.3 heatmap & materiality gate on an existing audit")
    p_snap.add_argument("ticker", help="Saved showcase ID or ticker (e.g. TSLA, AI_CONTAGION)")

    p_serve = sub.add_parser("serve", help="Start the interactive FilingXRay web dashboard")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_rigor = sub.add_parser(
        "eval-rigor",
        help="Run non-circular RAG co-retrieval, external 10-event ground truth, and Snap 1.3 negative controls",
    )
    p_rigor.add_argument("--no-snap", action="store_true", help="Skip live Snap 1.3 negative-control API calls")

    p_bt = sub.add_parser(
        "backtest",
        help="Run the pre-registered point-in-time SEC enforcement backtest (blind Savant audits + peer controls)",
    )
    p_bt.add_argument("--phase", type=int, choices=[1, 2], default=1, help="Pre-registered backtest phase (1 or 2; default: 1)")
    p_bt.add_argument("--case", action="append", default=None, help="Case id from cases.json / phase2_cases.json (repeatable; default: all)")
    p_bt.add_argument("--no-controls", action="store_true", help="Skip the peer control runs")
    p_bt.add_argument("--skip-existing", action="store_true", help="Do not re-run cases that already have a saved run")
    p_bts = sub.add_parser("backtest-score", help="Offline: score saved backtest runs with the pre-registered rule")
    p_bts.add_argument("--phase", type=int, choices=[1, 2], default=1, help="Pre-registered backtest phase (1 or 2; default: 1)")

    sub.add_parser(
        "annotate",
        help="Offline: add evidence-span context metrics and the editorial layer (neutral titles, external validation) to every showcase",
    )

    args = parser.parse_args()

    if args.command == "audit":
        payload = run_full_audit(
            ticker=args.ticker,
            years=args.years,
            include_10q=args.q_filings,
            with_rag_benchmark=not args.no_rag,
            progress_cb=lambda m: print(f"[FilingXRay] {m}", flush=True),
            include_def14a=args.proxies,
            audit_id=args.id,
            display_title=args.title,
            max_total_tokens=args.max_tokens,
        )
        _print_audit_summary(payload)

    elif args.command == "audit-sector":
        payload = run_sector_contagion_audit(
            audit_id=args.id,
            sector_name=args.sector_name,
            tickers=args.tickers,
            years=args.years,
            include_10q=args.q_filings,
            target_max_tokens=args.max_tokens,
            with_rag_benchmark=not args.no_rag,
            progress_cb=lambda m: print(f"[FilingXRay] {m}", flush=True),
        )
        _print_audit_summary(payload)

    elif args.command == "refresh":
        payload = reverify_and_refresh_showcase(
            audit_id=args.audit_id,
            reclean_edgar=args.reclean,
            run_128k_rag=args.rag_128k,
            generate_sample_qa=args.sample_qa,
            progress_cb=lambda m: print(f"[FilingXRay] {m}", flush=True),
        )
        v = payload["report"]["verification_stats"]
        print(
            f"\nREFRESH COMPLETE: {payload['company_name']} ({payload['ticker']}) | "
            f"Verified: {v['verified_quotes']}/{v['total_quotes']} ({v['verification_rate_pct']}%) | "
            f"Exact/Normalized: {v['exact_or_normalized_quotes']}/{v['total_quotes']}"
        )

    elif args.command == "enrich-snap":
        payload = enrich_audit_with_snap(
            ticker=args.ticker,
            progress_cb=lambda m: print(f"[FilingXRay] {m}", flush=True),
        )
        st = payload["snap_analysis"]["telemetry"]
        print(
            f"\nSNAP 1.3 ENRICHMENT COMPLETE: {st['total_decisions']} decisions in {st['wall_seconds']}s "
            f"(avg gate: {st['avg_finding_gate_ms']}ms | input: {st['total_input_tokens']:,} tok | cost: ${st['estimated_cost_usd']:.4f})"
        )

    elif args.command == "serve":
        uvicorn.run("filing_xray.server:app", host=args.host, port=args.port, reload=False)

    elif args.command in ("backtest", "backtest-score"):
        import hashlib
        from .backtest import BACKTEST_DIR, CASES_PATH, RESULTS_PATH, RUNS_DIR, load_cases, run_case, run_id, score_all, write_results

        is_p2 = getattr(args, "phase", 1) == 2
        cases_path = BACKTEST_DIR / "phase2_cases.json" if is_p2 else CASES_PATH
        runs_dir = BACKTEST_DIR / "phase2_runs" if is_p2 else RUNS_DIR
        results_path = BACKTEST_DIR / "phase2_results.json" if is_p2 else RESULTS_PATH
        all_cases = load_cases(cases_path)

        if args.command == "backtest":
            cases = list(all_cases)
            if args.case:
                wanted = {c.upper() for c in args.case}
                cases = [c for c in cases if c["id"] in wanted]
            for case in cases:
                for control in (False,) if args.no_controls else (False, True):
                    if args.skip_existing and (runs_dir / f"{run_id(case, control)}.json").exists():
                        continue
                    try:
                        run_case(
                            case,
                            control=control,
                            runs_dir=runs_dir,
                            progress_cb=lambda m: print(f"[backtest] {m}", flush=True),
                        )
                    except Exception as exc:  # keep going: one failed run must not hide the others
                        print(f"[backtest] {run_id(case, control)} FAILED: {exc}", flush=True)
        results = score_all(runs_dir=runs_dir, cases=all_cases)
        if is_p2:
            sha = hashlib.sha256(cases_path.read_bytes()).hexdigest()
            results = {"phase": 2, "phase2_cases_sha256": sha, **results}
        path = write_results(results, path=results_path)
        print(f"\nBacktest: {results['case_hits']}/{results['cases_run']} enforcement cases hit, "
              f"{results['control_hits']}/{results['controls_run']} peer controls hit  ->  {path}")
        for r in results["runs"]:
            tag = "CONTROL" if r["is_control"] else "CASE   "
            ids = ", ".join(m["finding_id"] for m in r["matches"]) or "-"
            print(f"  {tag} {r['run_id']:<38} {'HIT ' if r['hit'] else 'miss'}  findings={r['fully_verified_findings']}/{r['findings']}  matched={ids}")

    elif args.command == "annotate":
        from .context_metrics import annotate_showcases
        from .pipeline import write_showcase_index

        rows = annotate_showcases()
        write_showcase_index()
        print(f"{'Audit':<14}{'Findings':>9}{'Long-ctx':>10}{'Cross-filing':>14}{'Local':>7}{'Median span':>14}{'Max span':>12}")
        for r in rows:
            print(
                f"{r['audit']:<14}{r['findings']:>9}{r['long_context']:>10}{r['cross_filing']:>14}{r['local']:>7}"
                f"{r['median_span_tokens']:>14,}{r['max_span_tokens']:>12,}"
            )

    elif args.command == "eval-rigor":
        import json
        from .eval_rigor import run_full_rigor_evaluation

        res = run_full_rigor_evaluation(run_live_snap_controls=not args.no_snap)
        print(json.dumps(res, indent=2))


def _print_audit_summary(payload: dict) -> None:
    t = payload["telemetry"]
    v = payload["report"]["verification_stats"]
    print("\n" + "=" * 72)
    print(f"AUDIT COMPLETE: {payload['company_name']} ({payload['ticker']})")
    print(f"  Prompt Tokens  : {t['prompt_tokens']:,} tokens in 1 request (0 vector DBs)")
    print(f"  Latency        : {t['latency_seconds']}s")
    print(f"  Savant Cost    : ${t['estimated_cost_usd']:.4f} (cached follow-up: ${t['cached_followup_cost_usd']:.4f})")
    print(
        f"  Quotes Verified: {v['verified_quotes']}/{v['total_quotes']} ({v['verification_rate_pct']}%) "
        f"[Exact/Norm: {v.get('exact_or_normalized_quotes', 0)}]"
    )
    if payload.get("rag_benchmark"):
        sc = payload["rag_benchmark"]["scorecard"]
        print(
            f"  64K RAG Score  : {sc['rag_caught_count']}/{sc['savant_findings_count']} "
            f"({sc['rag_recall_pct']}% recall vs Savant Full-Context)"
        )
        t128 = payload["rag_benchmark"].get("tier_128k")
        if t128:
            sc128 = t128["scorecard"]
            print(
                f"  128K RRF Score : {sc128['rag_caught_count']}/{sc128['savant_findings_count']} "
                f"({sc128['rag_recall_pct']}% recall vs Savant Full-Context)"
            )
    print("=" * 72)


if __name__ == "__main__":
    main()
