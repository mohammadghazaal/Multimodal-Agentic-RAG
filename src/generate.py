"""Answer generation via Groq (free tier), streamed, with forced inline
[n] citations tied to the numbered context chunks."""
from __future__ import annotations

from typing import Iterator

import structlog
from groq import Groq

from config import settings
from src.schema import RetrievedChunk, page_link

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """Answer ONLY from the provided context. If it doesn't
contain the answer, say so. Cite every claim inline as [1], [2] matching
the numbered chunks. Be concise."""


def _context_block(chunks: list[RetrievedChunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        loc = f"{c.metadata.doc_name}, p.{c.metadata.page_number}"
        if c.metadata.section_heading:
            loc += f", '{c.metadata.section_heading}'"
        lines.append(f"[{i}] ({loc})\n{c.text}")
    return "\n\n".join(lines)


def stream_answer(query: str, chunks: list[RetrievedChunk],
                  history: list[dict] | None = None) -> Iterator[dict]:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY not set (free key: console.groq.com)")

    client = Groq(api_key=settings.groq_api_key)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": f"Context:\n\n{_context_block(chunks)}\n\nQuestion: {query}"},
    ]
    log.info(
        "generate.stream.begin",
        model=settings.groq_model,
        n_chunks=len(chunks),
        q_len=len(query),
    )
    try:
        stream = client.chat.completions.create(
            model=settings.groq_model,
            messages=messages,
            temperature=settings.generation_temperature,
            max_tokens=settings.max_output_tokens,
            stream=True,
        )
        for event in stream:
            if event.choices and (delta := event.choices[0].delta.content):
                yield {"type": "token", "text": delta}
    except Exception:
        log.exception("generate.stream.failed", model=settings.groq_model)
        raise
    log.info("generate.stream.done")


NO_ANSWER_PHRASES = (
    "does not mention", "does not contain", "doesn't mention", "doesn't contain",
    "no information", "not mentioned in the context", "context does not",
    "cannot find", "can't find", "does not specify", "no relevant information",
)


def looks_like_no_answer(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in NO_ANSWER_PHRASES)


def build_citations(chunks: list[RetrievedChunk]) -> list[dict]:
    return [{"index": i, "doc_name": c.metadata.doc_name, "page": c.metadata.page_number,
             "section": c.metadata.section_heading, "chunk_type": c.metadata.chunk_type.value,
             "pdf_link": page_link(c.metadata.pdf_path, c.metadata.page_number),
             "rerank_score": c.rerank_score}
            for i, c in enumerate(chunks, 1)]
