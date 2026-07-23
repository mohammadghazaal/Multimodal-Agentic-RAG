"""Run: python tests/test_store.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.store import rrf_merge
from src.schema import RetrievedChunk, ChunkMetadata


def mk(cid):
    return RetrievedChunk(text="t", metadata=ChunkMetadata(
        chunk_id=cid, doc_id="d", doc_name="d.pdf", pdf_path="d.pdf", page_number=1))


vec = [mk("a"), mk("b"), mk("c")]
bm25 = [mk("c"), mk("d"), mk("a")]
fused = rrf_merge(vec, bm25, k=60)

ids = [c.metadata.chunk_id for c in fused]
assert set(ids) == {"a", "b", "c", "d"}, f"lost/gained ids: {ids}"
# a and c each rank #1 in one list, #3 in the other -> tied for top
assert set(ids[:2]) == {"a", "c"}, f"expected a,c on top, got {ids}"
assert all(c.rrf_score is not None for c in fused)
assert fused == sorted(fused, key=lambda c: c.rrf_score, reverse=True), "not sorted"

print(f"OK: fused order = {ids}")
