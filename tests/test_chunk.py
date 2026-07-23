"""Run: python tests/test_chunk.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunk import chunk_document
from src.schema import ChunkType

MD = """<!-- page: 1 -->
# Intro
Some opening text about transformers and attention.

Figure caption: A chart showing loss over epochs.

<!-- page: 2 -->
## Results
Table summary: BLEU scores by model size.
| a | b |
|---|---|
| 1 | 2 |
"""

nodes = chunk_document(MD, pdf_path="x/doc.pdf", doc_name="doc.pdf", embed_fn=None)

assert len(nodes) == 3, f"expected 3 blocks (text, image caption, table+rows merged), got {len(nodes)}"
assert nodes[0].metadata["page_number"] == 1
assert nodes[0].metadata["section_heading"] == "Intro"

pages = {n.metadata["page_number"] for n in nodes}
assert pages == {1, 2}, f"page split broken: {pages}"

types = [n.metadata["chunk_type"] for n in nodes]
assert ChunkType.IMAGE.value in types, "image caption not detected"
assert ChunkType.TABLE.value in types, "table summary not detected"

img = next(n for n in nodes if n.metadata["chunk_type"] == "image")
assert img.metadata["caption"] == "A chart showing loss over epochs."

ids = [n.id_ for n in nodes]
assert len(ids) == len(set(ids)), "chunk_id collision"

print(f"OK: {len(nodes)} chunks, pages={sorted(pages)}, types={set(types)}")
