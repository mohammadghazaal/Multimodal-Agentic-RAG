"""PDF -> Markdown via LlamaParse. SYNC only -- no asyncio.run()."""
from __future__ import annotations

from pathlib import Path

import structlog
from llama_parse import LlamaParse

from config import settings

log = structlog.get_logger(__name__)

PROMPT = """Convert this PDF page to Markdown.
1. Keep heading hierarchy (#, ##, ###) exactly.
2. For every image/chart/figure: no bare placeholder. Write 1-3 sentences
   describing what it shows, prefixed "Figure caption:".
3. For every table: reproduce as a Markdown table, preceded by one line
   "Table summary:" describing its contents.
4. Never merge content across pages."""


def parse_pdf(pdf_path: str) -> str:
    if not settings.llama_cloud_api_key:
        raise RuntimeError("LLAMA_CLOUD_API_KEY not set")
    log.info("parse.llamaparse.begin", pdf_path=pdf_path)
    try:
        parser = LlamaParse(
            api_key=settings.llama_cloud_api_key,
            result_type="markdown",
            parsing_instruction=PROMPT,
            split_by_page=True,
        )
        docs = parser.load_data(pdf_path)
        md = "\n\n".join(f"<!-- page: {i} -->\n{d.text}" for i, d in enumerate(docs, 1))
        Path(settings.parsed_md_dir, f"{Path(pdf_path).stem}.md").write_text(
            md, encoding="utf-8"
        )
        log.info("parse.llamaparse.done", pdf_path=pdf_path, n_pages=len(docs))
        return md
    except Exception:
        log.exception("parse.llamaparse.failed", pdf_path=pdf_path)
        raise
