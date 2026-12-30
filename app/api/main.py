"""FastAPI backend and web page. Run with `python -m app.api`, then open http://localhost:8000."""
from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.schemas import (
    EvidenceItem, HealthResponse, IngestResponse, QueryRequest, QueryResponse,
    SearchRequest, SearchResponse, StatsResponse,
)
from app.api.state import get_database, get_image_index, get_retriever, get_text_index, save_indexes
from app.config.settings import ROOT_DIR, settings
from app.embeddings.clip_embedder import get_embedder
from app.generation.generator import generate_answer
from app.generation.llm_client import get_llm_client
from app.ingestion.pipeline import ingest_path
from app.monitoring.drift import compute_drift
from app.monitoring.metrics import generation_metrics, retrieval_metrics

app = FastAPI(title="MultimodalRAG API", version="0.1.0")

# Public-demo protections (off by default). DEMO_MODE=true disables uploads and
# rate-limits the endpoints that cost compute or LLM quota, per client IP.
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in {"1", "true", "yes"}
_hits: dict = defaultdict(deque)


def _rate_limit(scope: str, limit: int, window_s: int = 3600):
    def dep(request: Request) -> None:
        if not DEMO_MODE:
            return
        forwarded = request.headers.get("x-forwarded-for", "")
        ip = forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")
        now, q = time.monotonic(), _hits[f"{scope}:{ip}"]
        while q and now - q[0] > window_s:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(status_code=429, detail=f"Demo rate limit: {limit} {scope} requests per hour.")
        q.append(now)

    return dep

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def _to_evidence_item(r) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=r.chunk_id, modality=r.modality, source=r.source,
        page_number=r.page_number, text_preview=(r.text[:280] if r.text else None),
        image_url=f"/images/{r.chunk_id}" if r.image_path else None, clip_score=r.clip_score, final_score=r.final_score,
        score_breakdown=r.score_breakdown,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ollama_ok = True
    try:
        get_llm_client()._available_models()
    except Exception:
        ollama_ok = False
    return HealthResponse(status="ok", uploads_enabled=not DEMO_MODE, ollama_reachable=ollama_ok, embedding_device=get_embedder().device)


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    db_stats = get_database().stats()
    return StatsResponse(
        **db_stats,
        faiss_text_vectors=get_text_index().ntotal,
        faiss_image_vectors=get_image_index().ntotal,
    )


@app.post("/ingest", response_model=list[IngestResponse])
async def ingest(file: UploadFile = File(...)) -> list[IngestResponse]:
    if DEMO_MODE:
        raise HTTPException(status_code=403, detail="Uploads are disabled in the public demo; it ships with a COCO image subset.")
    # Use a tmpdir (not NamedTemporaryFile) so the file keeps its original name —
    # ingest_path/_store_raw_copy derive `source`/`file_path` from the path's name,
    # and losing the original filename here would make every ingested document
    # traceable only to a random temp name instead of what the user uploaded.
    tmp_dir = Path(tempfile.mkdtemp())
    tmp_path = tmp_dir / Path(file.filename).name  # basename only — filename is user-controlled
    with open(tmp_path, "wb") as tmp:
        shutil.copyfileobj(file.file, tmp)
    try:
        results = ingest_path(
            tmp_path, get_database(), get_text_index(), get_image_index(), get_embedder(),
        )
        save_indexes()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return [
        IngestResponse(document_id=r.document_id, file_type=r.file_type, n_chunks=r.n_chunks, source=file.filename)
        for r in results
    ]


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(_rate_limit("search", 120))])
def search(req: SearchRequest) -> SearchResponse:
    if not req.query_text:
        raise HTTPException(status_code=400, detail="query_text is required")
    retriever = get_retriever()
    results, latency_ms = retriever.search_with_logging(
        query_text=req.query_text, top_k=req.top_k, rerank_top_k=req.rerank_top_k,
        modalities=tuple(req.modalities),
    )
    return SearchResponse(results=[_to_evidence_item(r) for r in results], latency_ms=latency_ms)


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(_rate_limit("query", 30))])
def query(req: QueryRequest) -> QueryResponse:
    retriever = get_retriever()
    evidence, retrieval_latency_ms = retriever.search_with_logging(
        query_text=req.query, top_k=req.top_k, rerank_top_k=req.rerank_top_k,
    )
    response = generate_answer(req.query, evidence, db=get_database())
    return QueryResponse(
        answer=response.answer, success=response.success, error=response.error, model=response.model,
        cited=response.cited, invalid_citations=response.invalid_citations,
        generation_latency_ms=response.latency_ms, retrieval_latency_ms=retrieval_latency_ms,
        evidence=[_to_evidence_item(r) for r in evidence],
    )


@app.get("/images/{chunk_id}")
def image(chunk_id: str) -> FileResponse:
    """Only files that ingestion stored, looked up by id, never by a path from the request."""
    row = get_database().get_chunk(chunk_id)
    path = Path(row["image_path"]).resolve() if row and isinstance(row["image_path"], str) else None
    if path is None or not path.is_file() or settings.data_dir.resolve() not in path.parents:
        raise HTTPException(status_code=404, detail="No such image")
    return FileResponse(path)


MIN_DRIFT_SAMPLES = 20


@app.get("/monitoring")
def monitoring() -> dict:
    """Latency, success counts and embedding drift (older half of the text index against the newer half)."""
    db, index = get_database(), get_text_index()
    drift = None
    if index.ntotal >= MIN_DRIFT_SAMPLES:
        vectors = index.index.reconstruct_n(0, index.ntotal)
        half = index.ntotal // 2
        report = compute_drift(vectors[:half], vectors[half:])
        drift = {"fraction": report.drift_fraction, "alert": bool(report.alert)}
    return {
        "retrieval": dataclasses.asdict(retrieval_metrics(db)),
        "generation": dataclasses.asdict(generation_metrics(db)),
        "drift": drift,
    }


# Last, so it never hides an API route.
app.mount("/", StaticFiles(directory=ROOT_DIR / "frontend", html=True), name="web")
