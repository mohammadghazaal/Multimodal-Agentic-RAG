"""Vector store (Chroma) + lexical index (BM25) + Reciprocal Rank Fusion.
Kept in one file: all three exist only to feed hybrid_search, splitting
them into separate packages bought nothing.

Every session gets its own Chroma collection + BM25 file, keyed by
`namespace` (the Streamlit session id). This is what stops session A's
uploads from showing up in session B's answers.

Note: BM25 index is rebuilt from the full collection on every ingest.
O(n) in chunk count, fine up to low tens of thousands. Old namespaces
are never cleaned up automatically -- data/chroma_db/ will accumulate
one collection + one .pkl per session over time; wipe the folder
periodically or add a TTL if this becomes a real deployment.
"""
from __future__ import annotations

import pickle
import re

import chromadb
import structlog
from rank_bm25 import BM25Okapi

from config import settings
from src.embed import embed_query, embed_texts
from src.schema import ChunkMetadata, RetrievedChunk

log = structlog.get_logger(__name__)

_client = None
_bm25_cache: dict[str, tuple] = {}  # namespace -> (chunks, BM25Okapi)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bm25_path(namespace: str):
    return settings.chroma_persist_dir / f"bm25_{namespace}.pkl"


def _collection(namespace: str):
    global _client
    if _client is None:
        log.info("chroma.init", persist_dir=str(settings.chroma_persist_dir))
        _client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    name = f"{settings.chroma_collection_name}_{namespace}"
    return _client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def upsert_nodes(nodes, namespace: str, batch_size: int = 64) -> None:
    col = _collection(namespace)
    log.info("store.upsert.begin", namespace=namespace, n_nodes=len(nodes))
    try:
        for i in range(0, len(nodes), batch_size):
            batch = nodes[i:i + batch_size]
            texts = [n.text for n in batch]
            col.upsert(
                ids=[n.id_ for n in batch],
                embeddings=embed_texts(texts),
                documents=texts,
                metadatas=[n.metadata for n in batch],
            )
        log.info("store.upsert.done", namespace=namespace, n_nodes=len(nodes))
    except Exception:
        log.exception("store.upsert.failed", namespace=namespace)
        raise


def _vector_search(query: str, top_k: int, doc_id: str | None, namespace: str) -> list[RetrievedChunk]:
    try:
        res = _collection(namespace).query(
            query_embeddings=[embed_query(query)],
            n_results=top_k,
            where={"doc_id": doc_id} if doc_id else None,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        log.exception("store.vector_search.failed", namespace=namespace, doc_id=doc_id)
        raise
    if not res["ids"] or not res["ids"][0]:
        return []
    return [RetrievedChunk(text=t, metadata=ChunkMetadata.from_dict(m), vector_score=1 - d)
            for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def rebuild_bm25(namespace: str) -> None:
    log.info("store.bm25.rebuild.begin", namespace=namespace)
    try:
        data = _collection(namespace).get(include=["documents", "metadatas"])
        chunks = [
            RetrievedChunk(text=t, metadata=ChunkMetadata.from_dict(m))
            for t, m in zip(data["documents"], data["metadatas"])
        ]
        tokenized = [_tokenize(c.text) for c in chunks] or [[""]]
        entry = (chunks, BM25Okapi(tokenized))
        _bm25_cache[namespace] = entry
        with open(_bm25_path(namespace), "wb") as f:
            pickle.dump(entry, f)
        log.info("store.bm25.rebuild.done", namespace=namespace, n_chunks=len(chunks))
    except Exception:
        log.exception("store.bm25.rebuild.failed", namespace=namespace)
        raise


def _load_bm25(namespace: str):
    if namespace in _bm25_cache:
        return _bm25_cache[namespace]
    path = _bm25_path(namespace)
    if path.exists():
        with open(path, "rb") as f:
            _bm25_cache[namespace] = pickle.load(f)
    else:
        rebuild_bm25(namespace)
    return _bm25_cache[namespace]


def _bm25_search(query: str, top_k: int, doc_id: str | None, namespace: str) -> list[RetrievedChunk]:
    chunks, bm25 = _load_bm25(namespace)
    scores = bm25.get_scores(_tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    out = []
    for i in order:
        if scores[i] <= 0:
            continue
        c = chunks[i]
        if doc_id and c.metadata.doc_id != doc_id:
            continue
        c = c.model_copy(update={"bm25_score": float(scores[i])})
        out.append(c)
    return out


def rrf_merge(vec: list[RetrievedChunk], bm25: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for rank, c in enumerate(vec):
        cid = c.metadata.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank + 1)
        by_id[cid] = c
    for rank, c in enumerate(bm25):
        cid = c.metadata.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank + 1)
        by_id.setdefault(cid, c).bm25_score = c.bm25_score
    for cid, c in by_id.items():
        c.rrf_score = scores[cid]
    return sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)


def hybrid_search(query: str, namespace: str, doc_id: str | None = None,
                   top_k: int | None = None) -> list[RetrievedChunk]:
    vec = _vector_search(query, settings.top_k_vector, doc_id, namespace)
    bm25 = _bm25_search(query, settings.top_k_bm25, doc_id, namespace)
    fused = rrf_merge(vec, bm25, settings.rrf_k)
    log.info(
        "store.hybrid_search.done",
        namespace=namespace,
        n_vec=len(vec),
        n_bm25=len(bm25),
        n_fused=len(fused),
    )
    return fused[:top_k or settings.top_k_fused]
