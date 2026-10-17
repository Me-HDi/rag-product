"""Stage-logger contract: one JSON object per stage record; per-run file in addition to stdout."""

import io
import json
import logging

import pytest

from rag_core import logging_setup
from rag_core.logging_setup import JsonLineFormatter, configure_run_logging, log_stage, stage_logger


@pytest.fixture()
def staged():
    """Capture log_stage output through the public stage logger with a scratch sink."""
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonLineFormatter())
    stage_logger.addHandler(handler)
    try:
        yield buf
    finally:
        stage_logger.removeHandler(handler)
        handler.close()


def test_format_stage_record_is_one_json_line_with_payload_fields():
    line = logging_setup.format_stage_record("retrieve", 41.5, doc_name="AMD_2022_10K.pdf", top_k=8)

    assert "\n" not in line
    assert json.loads(line) == {
        "stage": "retrieve",
        "latency_ms": 41.5,
        "doc_name": "AMD_2022_10K.pdf",
        "top_k": 8,
    }


def test_log_stage_emits_exact_record_through_the_stage_logger(staged):
    log_stage("generate", 120.25, citations=3)

    assert json.loads(staged.getvalue()) == {
        "stage": "generate",
        "latency_ms": 120.25,
        "citations": 3,
    }


def test_log_stage_also_writes_to_the_per_run_file(tmp_path):
    run_file = tmp_path / "run.jsonl"
    configure_run_logging(run_file)
    try:
        log_stage("rerank", 8.0, chunks=12)
    finally:
        configure_run_logging(None)  # detach and flush before reading

    lines = run_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"stage": "rerank", "latency_ms": 8.0, "chunks": 12}
