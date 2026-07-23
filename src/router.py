"""Query router: rewrites follow-ups into standalone queries, classifies
intent (text/image/table) so retrieval can bias toward the right
chunk_type. One cheap LLM call, degrades to a no-op on failure."""
from __future__ import annotations

import json

import structlog
from groq import Groq

from config import settings
from src.schema import ChunkType, RetrievedChunk

log = structlog.get_logger(__name__)

PROMPT = """Rewrite and classify a question for document retrieval.
Return ONLY JSON: {{"standalone_query": "...", "intent": "text|image|table"}}
Conversation:
{history}
Question: {question}"""


def route(question: str, history: list[dict] | None = None) -> dict:
    if not history:
        return {"standalone_query": question, "intent": ChunkType.TEXT}
    try:
        hist_str = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        client = Groq(api_key=settings.groq_api_key)
        resp = client.chat.completions.create(
            model=settings.router_model,
            temperature=0,
            max_tokens=200,
            messages=[{"role": "user", "content": PROMPT.format(history=hist_str, question=question)}],
        )
        data = json.loads(resp.choices[0].message.content)
        return {
            "standalone_query": data.get("standalone_query", question),
            "intent": ChunkType(data.get("intent", "text")),
        }
    except Exception as e:
        # Non-fatal: routing failure just means we lose the follow-up rewrite.
        log.warning("router.failed", error=str(e), question=question[:80])
        return {"standalone_query": question, "intent": ChunkType.TEXT}


def apply_bias(chunks: list[RetrievedChunk], intent: ChunkType, boost: float = 0.15) -> list[RetrievedChunk]:
    if intent == ChunkType.TEXT:
        return chunks
    for c in chunks:
        if c.metadata.chunk_type == intent and c.rrf_score is not None:
            c.rrf_score += boost
    return sorted(chunks, key=lambda c: c.rrf_score or 0, reverse=True)
