"""
Batch-ingest every PDF in data/raw_pdfs/ (or a path you pass in).

Usage:
    python scripts/ingest.py                       # ingest everything in data/raw_pdfs
    python scripts/ingest.py path/to/one/file.pdf  # ingest a single file
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src.logging_config import setup_logging
from src.pipeline import ingest_pdf

setup_logging()


def main() -> None:
    if len(sys.argv) > 1:
        targets = [Path(sys.argv[1])]
    else:
        targets = sorted(Path(settings.raw_pdf_dir).glob("*.pdf"))

    if not targets:
        print(f"No PDFs found in {settings.raw_pdf_dir}. Pass a path or drop files there.")
        return

    for pdf_path in targets:
        print(f"\n--- Ingesting {pdf_path.name} ---")
        result = ingest_pdf(str(pdf_path), doc_name=pdf_path.name, namespace="cli")
        print(
            f"  doc_id={result.doc_id}  chunks={result.num_chunks}  "
            f"pages={result.num_pages}  time={result.elapsed_seconds:.1f}s"
        )


if __name__ == "__main__":
    main()
