from __future__ import annotations
from enum import Enum
from pathlib import Path
from pydantic import BaseModel


class ChunkType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"


class ChunkMetadata(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    pdf_path: str
    page_number: int
    section_heading: str | None = None
    chunk_type: ChunkType = ChunkType.TEXT
    caption: str | None = None

    def to_dict(self) -> dict:
        d = self.model_dump()
        d["chunk_type"] = self.chunk_type.value
        return {k: (v if v is not None else "") for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkMetadata":
        return cls(**{**d, "chunk_type": ChunkType(d.get("chunk_type", "text")),
                       "section_heading": d.get("section_heading") or None,
                       "caption": d.get("caption") or None})


class RetrievedChunk(BaseModel):
    text: str
    metadata: ChunkMetadata
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


def safe_doc_id(pdf_path: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in Path(pdf_path).stem).lower()


def page_link(pdf_path: str, page: int) -> str:
    return f"{pdf_path}#page={page}"
