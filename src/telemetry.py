"""Structured JSON logging to stdout + persistent JSONL file, trace_id, and secret redaction."""

import json
import logging
import re
import uuid
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SECRET_PATTERN = re.compile(r"(ldai_[A-Za-z0-9_-]{6,}|sk-[A-Za-z0-9_-]{12,})")
_DEFAULT_LOG_PATH = Path("./data/logs/app.jsonl")
_configured_log_path: Path | None = None


def generate_trace_id() -> str:
    """Return short unique correlation ID for a single request."""
    return uuid.uuid4().hex[:12]


def redact_secrets(value: str) -> str:
    """Mask any accidental API key pattern before logging or output."""
    return _SECRET_PATTERN.sub("[REDACTED_KEY]", value)


def _redact_obj(value: object) -> object:
    """Recursively mask secrets in nested dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {k: _redact_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_obj(v) for v in value]
    return value


def configure_logging(log_file_path: Path | None = None) -> logging.Logger:
    """Configure logger with console StreamHandler and RotatingFileHandler."""
    global _configured_log_path
    target_path = (log_file_path or _DEFAULT_LOG_PATH).resolve()
    logger = logging.getLogger("hybrid_rag")

    if logger.handlers and _configured_log_path == target_path:
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter("%(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        target_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.setLevel(logging.INFO)
    logger.propagate = False
    _configured_log_path = target_path
    return logger


def log_event(trace_id: str, stage: str, **fields: object) -> None:
    """Emit a single structured JSON log line to console and app.jsonl."""
    payload: dict[str, object] = {
        "ts": datetime.now(UTC).isoformat(),
        "trace_id": trace_id,
        "stage": stage,
    }
    for key, val in fields.items():
        payload[key] = _redact_obj(val)

    logger = configure_logging(_configured_log_path)
    logger.info(json.dumps(payload, ensure_ascii=False, default=str))
