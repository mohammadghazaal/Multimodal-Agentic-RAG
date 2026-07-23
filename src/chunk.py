"""Header-aware + semantic chunking of LlamaParse Markdown.
Structural pass tracks page markers + heading stack, tags image/table
blocks by their caption prefix. Oversized blocks get split at semantic
(embedding-distance) breakpoints, falling back to token-budget grouping
if no embed_fn is given."""
from __future__ import annotations
import re
from dataclasses import dataclass
import numpy as np
from llama_index.core.schema import TextNode
from config import settings
from src.schema import ChunkMetadata, ChunkType, safe_doc_id

HEADER_RE = re.compile(r"^(#{1,3})\s+(.*)$")
PAGE_RE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->$")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class Block:
    text: str
    page: int
    heading: str | None
    ctype: ChunkType = ChunkType.TEXT
    caption: str | None = None


def _classify(text: str) -> tuple[ChunkType, str | None]:
    t = text.strip()
    if t.startswith("Figure caption:"):
        return ChunkType.IMAGE, t[len("Figure caption:"):].strip()
    if t.startswith("Table summary:"):
        return ChunkType.TABLE, t[len("Table summary:"):].strip()
    return ChunkType.TEXT, None


def _structural_pass(md: str) -> list[Block]:
    blocks, stack, page, buf = [], [], 1, []

    def flush():
        raw = "\n".join(buf).strip()
        buf.clear()
        for unit in filter(None, (u.strip() for u in re.split(r"\n\s*\n", raw))):
            ctype, caption = _classify(unit)
            blocks.append(Block(unit, page, " > ".join(stack) or None, ctype, caption))

    for line in md.splitlines():
        if m := PAGE_RE.match(line.strip()):
            flush(); page = int(m.group(1)); continue
        if m := HEADER_RE.match(line):
            flush(); stack[:] = stack[:len(m.group(1)) - 1] + [m.group(2).strip()]; continue
        buf.append(line)
    flush()
    return blocks


def _tok_estimate(text: str) -> int:
    # 4-chars/token heuristic, no tokenizer dep. Off by ~20% on code/CJK.
    return max(1, len(text) // 4)


def _semantic_split(text: str, embed_fn=None) -> list[str]:
    sents = [s.strip() for s in SENT_RE.split(text) if s.strip()]
    if len(sents) <= 1:
        return [text]

    breaks = set()
    if embed_fn:
        vecs = np.array(embed_fn(sents))
        dists = [1 - np.dot(vecs[i], vecs[i+1]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[i+1]) + 1e-8)
                  for i in range(len(vecs) - 1)]
        thresh = np.percentile(dists, settings.semantic_breakpoint_percentile)
        breaks = {i for i, d in enumerate(dists) if d > thresh}

    groups, cur, cur_tok = [], [], 0
    for i, s in enumerate(sents):
        cur.append(s); cur_tok += _tok_estimate(s)
        if i in breaks or cur_tok >= settings.chunk_size_tokens:
            groups.append(" ".join(cur))
            carry, carry_tok = [], 0
            for s2 in reversed(cur):
                carry.insert(0, s2); carry_tok += _tok_estimate(s2)
                if carry_tok >= settings.chunk_overlap_tokens:
                    break
            cur, cur_tok = carry, carry_tok
    if cur:
        groups.append(" ".join(cur))
    return groups


def chunk_document(md: str, pdf_path: str, doc_name: str, embed_fn=None) -> list[TextNode]:
    doc_id = safe_doc_id(pdf_path)
    nodes, n = [], 0
    for b in _structural_pass(md):
        pieces = [b.text] if b.ctype != ChunkType.TEXT or _tok_estimate(b.text) <= settings.chunk_size_tokens \
            else _semantic_split(b.text, embed_fn)
        for piece in pieces:
            n += 1
            meta = ChunkMetadata(chunk_id=f"{doc_id}_p{b.page}_c{n}", doc_id=doc_id, doc_name=doc_name,
                                  pdf_path=pdf_path, page_number=b.page, section_heading=b.heading,
                                  chunk_type=b.ctype, caption=b.caption)
            nodes.append(TextNode(text=piece, id_=meta.chunk_id, metadata=meta.to_dict()))
    return nodes
