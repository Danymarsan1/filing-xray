"""FastAPI server for FilingXRay interactive web dashboard, sector contagion audits, and auto-hydrated live Q&A."""

from __future__ import annotations

import threading
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .analyzer import run_cached_followup
from .config import SHOWCASE_DIR, WEB_DIR
from .edgar import ensure_local_corpus
from .pipeline import (
    list_saved_audits,
    load_saved_audit,
    run_full_audit,
    run_sector_contagion_audit,
    verify_citations_list,
    write_showcase_index,
)

app = FastAPI(title="FilingXRay — SubQ Savant Forensic SEC Intelligence", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory background job tracker for live ticker & sector audits
JOBS: dict[str, dict[str, Any]] = {}


class AuditRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=32)
    years: int = Field(default=10, ge=2, le=12)
    include_10q: int = Field(default=4, ge=0, le=12)
    include_def14a: int = Field(default=0, ge=0, le=12)
    with_rag_benchmark: bool = True
    api_key: str | None = None


class SectorAuditRequest(BaseModel):
    audit_id: str = Field(default="AI_CONTAGION", min_length=2, max_length=32)
    sector_name: str = Field(
        default="AI Infrastructure & Hyperscaler Capex Contagion",
        min_length=3,
        max_length=120,
    )
    tickers: list[str] = Field(default_factory=lambda: ["NVDA", "MSFT", "META", "ORCL"])
    years: int = Field(default=10, ge=2, le=12)
    include_10q: int = Field(default=2, ge=0, le=6)
    target_max_tokens: int = Field(default=3_650_000, ge=500_000, le=3_900_000)
    with_rag_benchmark: bool = True
    api_key: str | None = None


class AskRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=32)
    question: str = Field(..., min_length=4, max_length=1000)
    api_key: str | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> Any:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>FilingXRay UI not built yet</h1>")
    return FileResponse(html_path)


@app.get("/api/showcases")
def get_showcases() -> dict[str, Any]:
    return {"audits": list_saved_audits()}


@app.get("/data/showcase/{name}")
def get_static_showcase_file(name: str) -> Any:
    safe_name = name.strip()
    if "/" in safe_name or "\\" in safe_name or ".." in safe_name:
        raise HTTPException(status_code=400, detail="Invalid showcase filename")
    if not safe_name.endswith(".json"):
        safe_name = f"{safe_name}.json"

    if safe_name.lower() == "index.json":
        idx_path = SHOWCASE_DIR / "index.json"
        if not idx_path.exists():
            idx_path = write_showcase_index()
        return FileResponse(idx_path, media_type="application/json")

    target = (SHOWCASE_DIR / safe_name).resolve()
    if target.parent != SHOWCASE_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail=f"Showcase file '{safe_name}' not found")
    return FileResponse(target, media_type="application/json")


@app.get("/api/audit/{ticker}")
def get_audit(ticker: str) -> dict[str, Any]:
    data = load_saved_audit(ticker)
    if not data:
        raise HTTPException(status_code=404, detail=f"No saved audit for '{ticker.upper()}'")
    return data


@app.post("/api/audit")
def start_audit(req: AuditRequest) -> dict[str, Any]:
    job_id = str(uuid.uuid4())[:8]
    ticker = req.ticker.strip().upper()
    JOBS[job_id] = {
        "job_id": job_id,
        "ticker": ticker,
        "status": "running",
        "logs": [f"Queued 1-shot SEC EDGAR forensic audit for {ticker}..."],
        "error": None,
    }

    def _worker() -> None:
        try:
            run_full_audit(
                ticker=ticker,
                years=req.years,
                include_10q=req.include_10q,
                include_def14a=req.include_def14a,
                with_rag_benchmark=req.with_rag_benchmark,
                api_key=req.api_key or None,
                progress_cb=lambda msg: JOBS[job_id]["logs"].append(msg),
            )
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["logs"].append(f"ERROR: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "ticker": ticker, "status": "running"}


@app.post("/api/audit-sector")
def start_sector_audit(req: SectorAuditRequest) -> dict[str, Any]:
    job_id = str(uuid.uuid4())[:8]
    audit_id = req.audit_id.strip().upper()
    clean_tickers = [t.strip().upper() for t in req.tickers if t.strip()]
    JOBS[job_id] = {
        "job_id": job_id,
        "ticker": audit_id,
        "status": "running",
        "logs": [
            f"Queued ~3.5M-token multi-company sector contagion audit {audit_id} ({', '.join(clean_tickers)})..."
        ],
        "error": None,
    }

    def _worker() -> None:
        try:
            run_sector_contagion_audit(
                audit_id=audit_id,
                sector_name=req.sector_name,
                tickers=clean_tickers,
                years=req.years,
                include_10q=req.include_10q,
                target_max_tokens=req.target_max_tokens,
                with_rag_benchmark=req.with_rag_benchmark,
                api_key=req.api_key or None,
                progress_cb=lambda msg: JOBS[job_id]["logs"].append(msg),
            )
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["logs"].append(f"ERROR: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "ticker": audit_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/ask")
def ask_followup(req: AskRequest) -> dict[str, Any]:
    audit_id = req.ticker.strip().upper()
    saved_audit = load_saved_audit(audit_id)

    try:
        corpus_text, raw_map, doc_meta_map = ensure_local_corpus(
            audit_id, showcase_payload=saved_audit
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Corpus for '{audit_id}' not found. Run an audit for {audit_id} first ({exc}).",
        ) from exc

    is_sector_audit = bool(saved_audit.get("is_sector_audit", False)) if saved_audit else False
    if saved_audit and saved_audit.get("company_name"):
        company_name = saved_audit["company_name"]
    else:
        first_meta = next(iter(doc_meta_map.values()), {})
        company_name = first_meta.get("company_name", audit_id)

    tickers_list = (
        saved_audit.get("tickers")
        if (saved_audit and saved_audit.get("tickers"))
        else [audit_id]
    )

    parsed, telemetry = run_cached_followup(
        company_name=company_name,
        ticker=audit_id,
        corpus_text=corpus_text,
        question=req.question,
        api_key=req.api_key or None,
        is_sector_audit=is_sector_audit,
        tickers=tickers_list,
    )

    citations = verify_citations_list(
        parsed.get("citations", []),
        raw_map=raw_map,
        doc_meta_map=doc_meta_map,
    )

    return {
        "ticker": audit_id,
        "question": req.question,
        "answer": parsed.get("answer", ""),
        "citations": citations,
        "telemetry": telemetry,
    }
