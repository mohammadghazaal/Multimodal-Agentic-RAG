"""Local cross-encoder reranking, no API cost.

Model is loaded once -- either eagerly at app startup via warmup_reranker()
(recommended for the FastAPI server so the first user query isn't a 10s wait),
or lazily on first call (fine for CLI/batch use).
"""
from __future__ import annotations

import time

import structlog
from sentence_transformers import CrossEncoder

from config import settings
from src.schema import RetrievedChunk

log = structlog.get_logger(__name__)

_model: CrossEncoder | None = None


def warmup_reranker() -> None:
    """Load the cross-encoder into memory. Safe to call multiple times.

    Call this at server startup (see api.py lifespan) so the first query
    doesn't pay the model-load cost.
    """
    global _model
    if _model is not None:
        return
    t0 = time.perf_counter()
    log.info("reranker.warmup.start", model=settings.reranker_model)
    _model = CrossEncoder(settings.reranker_model)
    # A tiny throwaway predict forces the underlying transformer to actually
    # build its graph & allocate tensors -- otherwise the FIRST real query
    # still pays a couple of seconds.
    _model.predict([("warmup", "warmup")])
    log.info(
        "reranker.warmup.done",
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    global _model
    if not chunks:
        return []
    if _model is None:
        # Fallback path (CLI, tests). In the API path warmup_reranker()
        # will have already run at startup.
        warmup_reranker()
    try:
        scores = _model.predict([(query, c.text) for c in chunks])
    except Exception:
        log.exception("reranker.predict_failed", num_chunks=len(chunks))
        raise
    for c, s in zip(chunks, scores):
        c.rerank_score = float(s)
    return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[
        : top_k or settings.top_k_final
    ]
