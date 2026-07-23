"""Free, local, no-LLM parsing via markitdown. Handles pdf, docx, pptx,
xlsx, csv, json, xml, html, txt, zip -- no API key needed.
PDFs get per-page split for accurate page numbers; other formats have
no page concept, so they become a single page 1.
"""
from __future__ import annotations

import re
from pathlib import Path

import structlog
from markitdown import MarkItDown
from pypdf import PdfReader, PdfWriter

from config import settings

log = structlog.get_logger(__name__)

_converter = MarkItDown()
SUPPORTED_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".json", ".xml", ".html", ".txt", ".zip"}
_TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    text = _TAG_RE.sub("", text)
    text = re.sub(r"about:blank", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _convert(path: str) -> str:
    return _clean(_converter.convert(path).text_content)


def _parse_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    parts = []
    for i, page in enumerate(reader.pages, start=1):
        writer = PdfWriter()
        writer.add_page(page)
        tmp = Path(settings.parsed_md_dir) / f"_tmp_p{i}.pdf"
        with open(tmp, "wb") as f:
            writer.write(f)
        try:
            parts.append(f"<!-- page: {i} -->\n{_convert(str(tmp))}")
        finally:
            tmp.unlink(missing_ok=True)
    return "\n\n".join(parts)


def parse_local(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"markitdown track doesn't support {ext}")
    log.info("parse.local.begin", file_path=file_path, ext=ext)
    try:
        md = _parse_pdf(file_path) if ext == ".pdf" else f"<!-- page: 1 -->\n{_convert(file_path)}"
        Path(settings.parsed_md_dir, f"{Path(file_path).stem}.md").write_text(
            md, encoding="utf-8"
        )
        log.info("parse.local.done", file_path=file_path, md_len=len(md))
        return md
    except Exception:
        log.exception("parse.local.failed", file_path=file_path)
        raise
