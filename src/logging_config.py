"""Structured JSON logging with request-scoped context.

Why: `print()` and plain `logging` lose the trail when something breaks in
production. With this, every log line for a single /api/chat request carries
the same `request_id`, so you can grep one ID and see the full journey
(routing -> hybrid search -> rerank -> generation).

Usage:
    # once, at process start (api.py):
    from src.logging_config import setup_logging
    setup_logging()

    # anywhere:
    import structlog
    log = structlog.get_logger(__name__)
    log.info("hybrid_search.done", num_candidates=len(fused), namespace=ns)
"""
from __future__ import annotations

import logging
import sys
import uuid
from contextvars import ContextVar

import structlog

from config import settings

# Per-request context that any log call inside the request will pick up.
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


def _add_request_id(_, __, event_dict: dict) -> dict:
    event_dict["request_id"] = request_id_var.get()
    return event_dict


def setup_logging() -> None:
    """Configure stdlib logging + structlog to emit JSON to stdout."""
    level = settings.log_level.upper()
    timestamper = structlog.processors.TimeStamper(fmt="iso")

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        _add_request_id,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.log_format == "console":
        renderer = structlog.dev.ConsoleRenderer(colors=True)
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(level)
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Route stdlib logs (uvicorn, chromadb, sentence-transformers) through
    # structlog so everything is JSON.
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                renderer,
            ],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)

    # Quiet down libraries that are chatty at INFO.
    for noisy in ("chromadb", "httpx", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def new_request_id() -> str:
    """Generate a new request id and set it in the context var."""
    rid = uuid.uuid4().hex[:12]
    request_id_var.set(rid)
    return rid
