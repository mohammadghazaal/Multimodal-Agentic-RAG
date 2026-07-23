"""Run: python tests/test_generate.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generate import build_citations, _context_block
from src.schema import RetrievedChunk, ChunkMetadata

m = ChunkMetadata(chunk_id="a_p1_c1", doc_id="a", doc_name="a.pdf", pdf_path="a.pdf",
                   page_number=1, section_heading="Intro")
chunks = [RetrievedChunk(text="hello world", metadata=m, rerank_score=0.9)]

ctx = _context_block(chunks)
assert "[1]" in ctx and "a.pdf, p.1, 'Intro'" in ctx, ctx

cites = build_citations(chunks)
assert cites[0]["index"] == 1
assert cites[0]["pdf_link"] == "a.pdf#page=1"
assert cites[0]["chunk_type"] == "text"

print("OK:", cites)
