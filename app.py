"""
Streamlit frontend.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import streamlit as st

from config import settings
from frontend.components import (
    load_css,
    render_chunk_viewer,
    render_citation_chips,
    render_latency_badges,
    render_pdf_preview,
)
from src.generate import looks_like_no_answer
from src.pipeline import IngestResult, answer_stream, ingest_pdf

st.set_page_config(page_title="Multimodal Agentic RAG", page_icon="📚", layout="wide")
load_css()

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
if "documents" not in st.session_state:
    st.session_state.documents = {}
if "active_doc_id" not in st.session_state:
    st.session_state.active_doc_id = None
if "chats" not in st.session_state:
    first_id = uuid.uuid4().hex[:8]
    st.session_state.chats = {first_id: {"title": "New chat", "messages": []}}
    st.session_state.active_chat_id = first_id


def _handle_upload(uploaded_file, track: str) -> None:
    dest = Path(settings.raw_pdf_dir) / uploaded_file.name
    with open(dest, "wb") as f:
        shutil.copyfileobj(uploaded_file, f)

    with st.spinner(f"Parsing ({track}), chunking, and indexing {uploaded_file.name}..."):
        result: IngestResult = ingest_pdf(str(dest), doc_name=uploaded_file.name,
                                          namespace=st.session_state.session_id, track=track)

    st.session_state.documents[result.doc_id] = {
        "name": result.doc_name,
        "path": str(dest),
        "pages": result.num_pages,
        "chunks": result.num_chunks,
    }
    st.session_state.active_doc_id = result.doc_id
    st.toast(
        f"Indexed {result.doc_name}: {result.num_chunks} chunks across "
        f"{result.num_pages} pages in {result.elapsed_seconds:.1f}s",
        icon="✅",
    )


def _new_chat() -> None:
    active = st.session_state.chats.get(st.session_state.active_chat_id)
    if active and active["title"] == "New chat" and not active["messages"]:
        return
    new_id = uuid.uuid4().hex[:8]
    st.session_state.chats[new_id] = {"title": "New chat", "messages": []}
    st.session_state.active_chat_id = new_id


def _delete_chat(chat_id: str) -> None:
    del st.session_state.chats[chat_id]
    if not st.session_state.chats:
        new_id = uuid.uuid4().hex[:8]
        st.session_state.chats[new_id] = {"title": "New chat", "messages": []}
        st.session_state.active_chat_id = new_id
    elif st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))


with st.sidebar:
    if st.button("＋ New chat", use_container_width=True):
        _new_chat()
        st.rerun()

    st.markdown("#### Chats")
    for chat_id, chat in reversed(list(st.session_state.chats.items())):
        active = chat_id == st.session_state.active_chat_id
        label = ("● " if active else "") + chat["title"]
        col_select, col_delete = st.columns([5, 1])
        with col_select:
            if st.button(label, key=f"chat_{chat_id}", use_container_width=True):
                st.session_state.active_chat_id = chat_id
                st.rerun()
        with col_delete:
            if st.button("🗑", key=f"del_{chat_id}"):
                _delete_chat(chat_id)
                st.rerun()

    st.markdown("---")
    st.markdown("#### 📚 Document library")

    track_label = st.radio("Parsing track", ["⚡ Text-only (fast, free)", "🖼️ Image & Table (LlamaParse)"])
    track = "text" if track_label.startswith("⚡") else "multimodal"
    file_types = ["pdf"] if track == "multimodal" else [
        "pdf", "docx", "pptx", "xlsx", "csv", "json", "xml", "html", "txt"
    ]

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    uploaded = st.file_uploader("Upload a file", type=file_types, key=f"uploader_{st.session_state.uploader_key}")
    if uploaded is not None and uploaded.name not in {
        d["name"] for d in st.session_state.documents.values()
    }:
        _handle_upload(uploaded, track)
        st.session_state.uploader_key += 1
        st.rerun()

    if st.session_state.documents:
        options = {"All documents": None} | {
            d["name"]: doc_id for doc_id, d in st.session_state.documents.items()
        }
        choice = st.selectbox("Search scope", list(options.keys()))
        st.session_state.active_doc_id = options[choice]
    else:
        st.caption("Upload a file to get started.")

    st.markdown("---")
    with st.expander("⚙️ Tech stack"):
        st.caption(
            f"Embeddings: `{settings.embed_model}` (Ollama)  \n"
            f"Generation: `{settings.groq_model}` (Groq)  \n"
            f"Reranker: `{settings.reranker_model}`  \n"
            f"Retrieval: hybrid (vector + BM25) → RRF → rerank"
        )

active_chat = st.session_state.chats[st.session_state.active_chat_id]

st.markdown(
    '<div class="hero-banner">'
    '<h1>Multimodal Agentic <span class="accent-underline">RAG</span></h1>'
    '<p>From Documents to Decisions.</p>'
    '</div>',
    unsafe_allow_html=True,
)

for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            render_citation_chips(msg["citations"])
        if msg.get("chunks"):
            render_chunk_viewer(msg["chunks"])
        if msg.get("latency"):
            with st.expander("⏱ Latency & tokens"):
                render_latency_badges(msg["latency"])

question = st.chat_input("Ask something about your documents...")

if question:
    if not st.session_state.documents:
        st.warning("Upload a file first.")
        st.stop()

    if active_chat["title"] == "New chat":
        active_chat["title"] = question[:40] + ("…" if len(question) > 40 else "")

    active_chat["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history_for_router = [
        {"role": m["role"], "content": m["content"]} for m in active_chat["messages"][:-1]
    ]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        streamed_text = ""
        final_chunks, citations, latency = [], [], {}

        gen = answer_stream(
            question,
            namespace=st.session_state.session_id,
            history=history_for_router,
            doc_id=st.session_state.active_doc_id,
        )

        with st.spinner("🔴 Searching…"):
            first_event = next(gen)  # always the "chunks" event

        final_chunks = first_event["chunks"]
        citations = first_event["citations"]
        if not final_chunks:
            placeholder.info("No relevant information found in the uploaded document(s).")

        for event in gen:
            if event["type"] == "token":
                streamed_text += event["text"]
                placeholder.markdown(streamed_text + "▌")
            elif event["type"] == "done":
                placeholder.markdown(streamed_text)
                latency = event["latency"]

        no_answer = looks_like_no_answer(streamed_text)
        if final_chunks and not no_answer:
            if citations:
                render_citation_chips(citations)
            render_chunk_viewer(final_chunks)
        if latency:
            with st.expander("⏱ Latency & tokens"):
                render_latency_badges(latency, token_estimate=len(streamed_text) // 4)

        active_chat["messages"].append(
            {
                "role": "assistant",
                "content": streamed_text,
                "citations": citations if (final_chunks and not no_answer) else [],
                "chunks": final_chunks if not no_answer else [],
                "latency": latency,
            }
        )

if st.session_state.active_doc_id and st.session_state.documents:
    doc = st.session_state.documents.get(st.session_state.active_doc_id)
    if doc:
        with st.expander(f"📄 Preview: {doc['name']}"):
            render_pdf_preview(doc["path"])
