"""Structured JSON-lines per-stage logging.

One JSON object per stage record — `stage`, `latency_ms`, then arbitrary payload fields —
emitted to the console and, when configured for the run, to a per-run log file in addition
(spec Logging decision; stages: retrieve, rerank, generate).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any


class JsonLineFormatter(logging.Formatter):
    """Format a record carrying a dict message as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.msg if isinstance(record.msg, dict) else record.getMessage()
        return _dumps(message)


def _dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


stage_logger = logging.getLogger("rag_core.stage")
stage_logger.setLevel(logging.INFO)
stage_logger.propagate = False
_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(JsonLineFormatter())
stage_logger.addHandler(_console_handler)

_file_handler: logging.FileHandler | None = None


def format_stage_record(stage: str, latency_ms: float, **payload_fields: Any) -> str:
    """One JSON line describing a stage run: stage name, latency, then payload fields."""
    record: dict[str, Any] = {"stage": stage, "latency_ms": latency_ms}
    record.update(payload_fields)
    return _dumps(record)


def log_stage(stage: str, latency_ms: float, **payload_fields: Any) -> None:
    """Emit one stage record to every configured sink (console + per-run file if any)."""
    stage_logger.info(format_stage_record_dict(stage, latency_ms, **payload_fields))


def format_stage_record_dict(
    stage: str, latency_ms: float, **payload_fields: Any
) -> dict[str, Any]:
    """The record payload as a dict; `log_stage` sends it through the stage logger."""
    record: dict[str, Any] = {"stage": stage, "latency_ms": latency_ms}
    record.update(payload_fields)
    return record


def configure_run_logging(run_file: Path | None) -> None:
    """Attach a per-run log file sink; `None` detaches it (and flushes/closes the file)."""
    global _file_handler
    if _file_handler is not None:
        stage_logger.removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None
    if run_file is not None:
        run_file = Path(run_file)
        run_file.parent.mkdir(parents=True, exist_ok=True)
        _file_handler = logging.FileHandler(run_file, encoding="utf-8")
        _file_handler.setFormatter(JsonLineFormatter())
        stage_logger.addHandler(_file_handler)
