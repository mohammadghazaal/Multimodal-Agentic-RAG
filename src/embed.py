"""Local embeddings via Ollama. `ollama pull bge-m3` before use."""
from __future__ import annotations

import structlog
from llama_index.embeddings.ollama import OllamaEmbedding

from config import settings

log = structlog.get_logger(__name__)

_embedder = None


def _get():
    global _embedder
    if _embedder is None:
        log.info(
            "embed.init",
            model=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
        _embedder = OllamaEmbedding(
            model_name=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        return _get().get_text_embedding_batch(texts, show_progress=False)
    except Exception:
        log.exception("embed.batch_failed", n_texts=len(texts))
        raise


def embed_query(text: str) -> list[float]:
    try:
        return _get().get_query_embedding(text)
    except Exception:
        log.exception("embed.query_failed", text_len=len(text))
        raise
