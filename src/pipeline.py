"""Orchestration only. app.py and scripts/ingest.py both import this,
neither should reach into src.store/src.chunk/etc directly."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Iterator

import structlog

from config import settings
from src.chunk import chunk_document
from src.embed import embed_texts
from src.generate import build_citations, stream_answer
from src.parse import parse_pdf
from src.parse_local import parse_local
from src.rerank import rerank
from src.router import apply_bias, route
from src.store import hybrid_search, rebuild_bm25, upsert_nodes

log = structlog.get_logger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    doc_name: str
    num_chunks: int
    num_pages: int
    elapsed_seconds: float


def ingest_pdf(pdf_path: str, doc_name: str, namespace: str, track: str = "multimodal") -> IngestResult:
    t0 = time.perf_counter()
    log.info("ingest.begin", pdf_path=pdf_path, doc_name=doc_name, track=track, namespace=namespace)
    try:
        md = parse_pdf(pdf_path) if track == "multimodal" else parse_local(pdf_path)
        nodes = chunk_document(md, pdf_path=pdf_path, doc_name=doc_name, embed_fn=embed_texts)
        upsert_nodes(nodes, namespace=namespace)
        rebuild_bm25(namespace=namespace)
        doc_id = nodes[0].metadata["doc_id"] if nodes else ""
        pages = max((n.metadata["page_number"] for n in nodes), default=0)
        result = IngestResult(doc_id, doc_name, len(nodes), pages, time.perf_counter() - t0)
        log.info(
            "ingest.done",
            doc_id=doc_id,
            num_chunks=result.num_chunks,
            num_pages=result.num_pages,
            elapsed_seconds=result.elapsed_seconds,
        )
        return result
    except Exception:
        log.exception("ingest.failed", pdf_path=pdf_path, track=track)
        raise


def retrieve(question: str, namespace: str, history: list[dict] | None = None, doc_id: str | None = None):
    t0 = time.perf_counter()
    r = route(question, history)
    latency = {"routing_ms": (time.perf_counter() - t0) * 1000}

    t0 = time.perf_counter()
    fused = apply_bias(hybrid_search(r["standalone_query"], namespace=namespace, doc_id=doc_id), r["intent"])
    latency["hybrid_search_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    final = rerank(r["standalone_query"], fused)
    final = [c for c in final if c.rerank_score is None or c.rerank_score >= settings.min_rerank_score]

    # Dedupe by (doc, page): cap at 2 chunks per page to avoid context bloat
    # when a single page had multiple relevant chunks.
    page_counts = Counter()
    deduped = []
    for c in final:
        key = (c.metadata.doc_id, c.metadata.page_number)
        if page_counts[key] < 2:
            page_counts[key] += 1
            deduped.append(c)
    final = deduped
    latency["rerank_ms"] = (time.perf_counter() - t0) * 1000

    log.info(
        "retrieve.done",
        namespace=namespace,
        intent=r["intent"].value if hasattr(r["intent"], "value") else r["intent"],
        n_final=len(final),
        latency_ms=latency,
    )
    return final, latency, r


def answer_stream(question: str, namespace: str, history: list[dict] | None = None,
                  doc_id: str | None = None) -> Iterator[dict]:
    final, latency, r = retrieve(question, namespace, history, doc_id)
    yield {"type": "chunks", "chunks": final, "citations": build_citations(final)}

    t0 = time.perf_counter()
    text = ""
    for ev in stream_answer(r["standalone_query"], final, history):
        text += ev["text"]
        yield ev
    latency["generation_ms"] = (time.perf_counter() - t0) * 1000
    yield {"type": "done", "answer": text, "latency": latency}
