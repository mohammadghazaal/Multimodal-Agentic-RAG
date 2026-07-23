"""
Reusable Streamlit rendering helpers. Kept separate from app.py so the
main app file stays readable as a top-to-bottom narrative of the chat
flow rather than being interleaved with markup.
"""
from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from src.schema import RetrievedChunk

_WS_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_preview(text: str) -> str:
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def load_css(path: str = "frontend/styles.css") -> None:
    css = Path(path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_citation_chips(citations: list[dict]) -> None:
    html = ""
    for c in citations:
        icon = {"text": "📄", "image": "🖼️", "table": "📊"}.get(c["chunk_type"], "📄")
        html += (
            f'<span class="citation-chip">'
            f'<span class="idx">[{c["index"]}]</span> {icon} {c["doc_name"]} · p.{c["page"]}'
            f"</span>"
        )
    st.markdown(html, unsafe_allow_html=True)


def render_chunk_viewer(chunks: list[RetrievedChunk], expanded: bool = False) -> None:
    with st.expander(f"🔍 Retrieved chunks ({len(chunks)})", expanded=expanded):
        for i, c in enumerate(chunks, start=1):
            meta = c.metadata
            scores = []
            if c.vector_score is not None:
                scores.append(f"vec {c.vector_score:.2f}")
            if c.bm25_score is not None:
                scores.append(f"bm25 {c.bm25_score:.2f}")
            if c.rrf_score is not None:
                scores.append(f"rrf {c.rrf_score:.3f}")
            if c.rerank_score is not None:
                scores.append(f"rerank {c.rerank_score:.2f}")
            score_str = " · ".join(scores)

            preview = _clean_preview(c.text)
            preview = preview[:400] + ("…" if len(preview) > 400 else "")
            section = f" · {meta.section_heading}" if meta.section_heading else ""

            html = (
                f'<div class="chunk-card">'
                f'<div class="meta">[{i}] {meta.doc_name} · p.{meta.page_number}{section} '
                f'· <span class="score">{score_str}</span></div>'
                f'{preview}'
                f'</div>'
            )
            st.markdown(html, unsafe_allow_html=True)


def render_latency_badges(latency: dict, token_estimate: int | None = None) -> None:
    items = [
        ("Routing", latency.get("routing_ms"), "ms"),
        ("Hybrid search", latency.get("hybrid_search_ms"), "ms"),
        ("Rerank", latency.get("rerank_ms"), "ms"),
        ("Generation", latency.get("generation_ms"), "ms"),
    ]
    if token_estimate is not None:
        items.append(("Est. tokens", token_estimate, ""))

    html = '<div class="metric-row">'
    for label, value, unit in items:
        display = f"{value:.0f}{unit}" if isinstance(value, (int, float)) else "–"
        html += f'<div class="metric-badge">{label}<span class="value">{display}</span></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_pdf_preview(pdf_path: str, page_number: int = 1, height: int = 500) -> None:
    st.markdown(
        f'<iframe src="{pdf_path}#page={page_number}" width="100%" height="{height}" '
        f'style="border:1px solid var(--border);border-radius:8px;"></iframe>',
        unsafe_allow_html=True,
    )


def render_image_preview(caption: str) -> None:
    st.info(f"🖼️ **Figure description:** {caption}")
