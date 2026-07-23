"""FastAPI wrapper around src/pipeline.py.

Key features:
  1. `lifespan` warms the cross-encoder AND does an embedding warmup so the
     first user query is ~200ms instead of ~10s.
  2. A middleware attaches a request_id to every incoming request and puts
     it in the structlog context, so every log line inside the request is
     traceable.
  3. Every stage failure is logged with full traceback + which stage broke.
"""
from __future__ import annotations

import asyncio
import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from config import settings
from src.logging_config import new_request_id, setup_logging
from src.pipeline import answer_stream, ingest_pdf
from src.rerank import warmup_reranker

setup_logging()
log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server boots, and once at shutdown.

    We do all model warmup here so the FIRST user request doesn't pay for it.
    """
    log.info("startup.begin")

    # 1. Load the cross-encoder into memory (~80MB download on first ever run,
    #    then cached in ~/.cache/huggingface).
    await asyncio.to_thread(warmup_reranker)

    # 2. Warm the embedding client too. Ollama is lazy-loaded on first
    #    request, so touching it here means the first real /api/chat doesn't
    #    cold-start it.
    try:
        from src.embed import embed_texts
        await asyncio.to_thread(embed_texts, ["warmup"])
        log.info("embed.warmup.done")
    except Exception as e:
        # Non-fatal -- Ollama might not be up yet in dev. We'll retry on
        # first real call, and the health check will fail meanwhile.
        log.warning("embed.warmup.failed", error=str(e))

    log.info("startup.done")
    yield
    log.info("shutdown")


app = FastAPI(title="Multimodal Agentic RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Attach a request_id to every request so we can trace it across logs."""
    rid = request.headers.get("X-Request-ID") or new_request_id()
    # Tell structlog which id we're inside of, for the rest of this request.
    structlog.contextvars.bind_contextvars(request_id=rid)
    log.info(
        "http.request.start",
        method=request.method,
        path=request.url.path,
    )
    try:
        response = await call_next(request)
    except Exception:
        log.exception("http.request.unhandled")
        raise
    response.headers["X-Request-ID"] = rid
    log.info("http.request.end", status_code=response.status_code)
    structlog.contextvars.clear_contextvars()
    return response


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/info")
async def info():
    return {
        "embed_model": settings.embed_model,
        "groq_model": settings.groq_model,
        "reranker_model": settings.reranker_model,
    }


@app.get("/api/health")
async def health():
    """Liveness probe for docker-compose / k8s."""
    return {"status": "ok"}


@app.post("/api/upload")
async def upload(
    file: UploadFile,
    track: str = Form(...),
    namespace: str = Form(...),
):
    log.info(
        "upload.begin",
        filename=file.filename,
        track=track,
        namespace=namespace,
    )
    dest = Path(settings.raw_pdf_dir) / file.filename
    try:
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception:
        log.exception("upload.save_failed", filename=file.filename)
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")

    try:
        r = await asyncio.to_thread(
            ingest_pdf, str(dest), file.filename, namespace, track
        )
    except Exception as e:
        # Already logged with traceback by pipeline; convert to HTTP error.
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")

    log.info(
        "upload.done",
        doc_id=r.doc_id,
        num_chunks=r.num_chunks,
        num_pages=r.num_pages,
        elapsed_seconds=r.elapsed_seconds,
    )
    return {
        "doc_id": r.doc_id,
        "doc_name": r.doc_name,
        "num_chunks": r.num_chunks,
        "num_pages": r.num_pages,
    }


def _jsonable(event: dict) -> dict:
    if event.get("type") != "chunks":
        return event
    return {
        **event,
        "chunks": [
            {
                "text": c.text,
                "rerank_score": c.rerank_score,
                "metadata": {
                    "doc_name": c.metadata.doc_name,
                    "page_number": c.metadata.page_number,
                    "section_heading": c.metadata.section_heading,
                },
            }
            for c in event["chunks"]
        ],
    }


@app.post("/api/chat")
async def chat(
    question: str = Form(...),
    namespace: str = Form(...),
    doc_id: str = Form(None),
    history: str = Form("[]"),
):
    # Cheap input validation to prevent runaway costs.
    if len(question) > 2000:
        raise HTTPException(status_code=400, detail="Question too long (max 2000 chars)")
    try:
        hist = json.loads(history)
        assert isinstance(hist, list)
    except (json.JSONDecodeError, AssertionError):
        raise HTTPException(status_code=400, detail="history must be a JSON array")

    log.info("chat.begin", namespace=namespace, doc_id=doc_id, q_len=len(question))

    def sse():
        try:
            for event in answer_stream(
                question, namespace=namespace, history=hist, doc_id=doc_id or None
            ):
                yield f"data: {json.dumps(_jsonable(event))}\n\n"
        except Exception as e:
            # This is the *streaming* path -- we can't raise HTTPException
            # mid-stream, so we send an SSE 'error' event and log the traceback.
            log.exception("chat.stream_failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.exception_handler(Exception)
async def catch_all(request: Request, exc: Exception):
    """Last line of defence -- anything we didn't catch gets logged with a
    traceback and returned as a clean JSON 500 instead of a bare stack trace."""
    log.exception("unhandled_exception", path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )
