"""Thin apps scaffolding: each app answers to --help and parses the eventual commands."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *argv],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_worker_help_lists_select_parse_ingest_and_alias():
    result = run("apps.worker", "--help")

    assert result.returncode == 0
    assert "select" in result.stdout
    assert "parse" in result.stdout
    assert "ingest" in result.stdout
    assert "alias" in result.stdout


def test_worker_parse_help_parses_and_advertises_the_pipeline():
    result = run("apps.worker", "parse", "--help")

    assert result.returncode == 0
    assert "parse cache" in result.stdout


def test_worker_select_help_parses():
    result = run("apps.worker", "select", "--help")

    assert result.returncode == 0


def test_worker_select_command_is_parsed_without_options():
    from apps.worker.__main__ import build_parser

    args = build_parser().parse_args(["select"])

    assert args.command == "select"


def test_worker_parse_command_is_parsed_without_options():
    from apps.worker.__main__ import build_parser

    args = build_parser().parse_args(["parse"])

    assert args.command == "parse"
    assert args.config == "default"
    assert args.limit is None  # the default runs the full playlist


def test_worker_parse_run_limits_the_playlist_to_its_first_n_filings(
    tmp_path, monkeypatch, unit_parsed_filing
):
    """--limit N keeps the FIRST N entries of the doc-selection list, in playlist order."""
    import argparse
    import dataclasses
    import json

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.unit_filing import WordTokenizer

    (tmp_path / "playlist.txt").write_text(
        "DOC_A_2023_10K\nDOC_B_2023_10K\nDOC_C_2023_10K\n", encoding="utf-8"
    )
    monkeypatch.setattr(worker, "DOC_SELECTION_LIST", tmp_path / "playlist.txt")
    monkeypatch.setattr(worker, "RESULTS_DIR", tmp_path / "results")

    def fake_parse_filing(doc_name, **_):
        return dataclasses.replace(unit_parsed_filing, doc_name=doc_name)

    monkeypatch.setattr(worker.parsing, "parse_filing", fake_parse_filing)
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _model: WordTokenizer()
    )
    monkeypatch.setattr(
        worker.parsing, "pdf_path", lambda doc_name, *, data_dir=None: tmp_path / f"{doc_name}.pdf"
    )
    monkeypatch.setattr(worker.parsing, "file_sha256", lambda _path: "f" * 64)
    monkeypatch.setattr(worker.parsing, "docling_version", lambda: "1.0.0")

    worker.run_parse(argparse.Namespace(command="parse", config="default", limit=2))
    configure_run_logging(None)  # detach the run sink; console-only onward

    records = [
        json.loads(line)
        for line in (tmp_path / "results" / "stage_logs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    # fetch and chunk both act on the limited playlist only: first N, unchanged order
    fetch = next(record for record in records if record["stage"] == "fetch")
    assert fetch["filings"] == 2
    chunked = [record["doc_name"] for record in records if record["stage"] == "chunk"]
    assert chunked == ["DOC_A_2023_10K", "DOC_B_2023_10K"]


def test_worker_parse_run_prefers_the_pinned_sample_filing(
    tmp_path, monkeypatch, unit_parsed_filing
):
    """The sample dump targets the pinned sample Filing, not just the first success."""
    import argparse
    import dataclasses
    import json

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.unit_filing import WordTokenizer

    (tmp_path / "playlist.txt").write_text(
        "DOC_A_2023_10K\nAMD_2022_10K\nDOC_C_2023_10K\n", encoding="utf-8"
    )
    monkeypatch.setattr(worker, "DOC_SELECTION_LIST", tmp_path / "playlist.txt")
    monkeypatch.setattr(worker, "RESULTS_DIR", tmp_path / "results")

    def fake_parse_filing(doc_name, **_):
        return dataclasses.replace(unit_parsed_filing, doc_name=doc_name)

    monkeypatch.setattr(worker.parsing, "parse_filing", fake_parse_filing)
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _model: WordTokenizer()
    )
    monkeypatch.setattr(
        worker.parsing, "pdf_path", lambda doc_name, *, data_dir=None: tmp_path / f"{doc_name}.pdf"
    )
    monkeypatch.setattr(worker.parsing, "file_sha256", lambda _path: "f" * 64)
    monkeypatch.setattr(worker.parsing, "docling_version", lambda: "1.0.0")

    worker.run_parse(argparse.Namespace(command="parse", config="default", limit=None))
    configure_run_logging(None)

    sample = tmp_path / "results" / "sample_AMD_2022_10K.json"
    assert sample.is_file()
    payload = json.loads(sample.read_text(encoding="utf-8"))
    assert payload["doc_name"] == "AMD_2022_10K"


def test_cli_help_lists_ask():
    result = run("apps.cli", "--help")

    assert result.returncode == 0
    assert "ask" in result.stdout


def test_eval_run_help_parses():
    result = run("apps.eval", "run", "--help")

    assert result.returncode == 0
    assert "--limit" in result.stdout


def test_worker_parse_run_logs_fetch_and_chunk_stages(tmp_path, monkeypatch, unit_parsed_filing):
    """run_parse stage-logs the pipeline end to end: fetch (with config) then per-Filing chunk."""
    import argparse
    import dataclasses
    import json

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.unit_filing import WordTokenizer

    (tmp_path / "playlist.txt").write_text("DOC_A_2023_10K\nDOC_B_2023_10K\n", encoding="utf-8")
    monkeypatch.setattr(worker, "DOC_SELECTION_LIST", tmp_path / "playlist.txt")
    monkeypatch.setattr(worker, "RESULTS_DIR", tmp_path / "results")

    def fake_parse_filing(doc_name, **_):
        return dataclasses.replace(unit_parsed_filing, doc_name=doc_name)

    # real build_chunks runs its own chunk stage log; the tokenizer stands in offline
    monkeypatch.setattr(worker.parsing, "parse_filing", fake_parse_filing)
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _model: WordTokenizer()
    )
    # the sample dump takes identity straight from file+docling; stand in for both
    def fake_pdf_path(doc_name, *, data_dir=None):
        return tmp_path / f"{doc_name}.pdf"

    monkeypatch.setattr(worker.parsing, "pdf_path", fake_pdf_path)
    monkeypatch.setattr(worker.parsing, "file_sha256", lambda _path: "f" * 64)
    monkeypatch.setattr(worker.parsing, "docling_version", lambda: "1.0.0")

    worker.run_parse(argparse.Namespace(command="parse", config="default", limit=None))
    configure_run_logging(None)  # detach the run sink; console-only onward

    records = [
        json.loads(line)
        for line in (tmp_path / "results" / "stage_logs.jsonl").read_text(encoding="utf-8")
        .splitlines()
    ]
    fetch = next(record for record in records if record["stage"] == "fetch")
    assert fetch["config"] == "default"  # the fetch record names its config
    assert fetch["filings"] == 2
    chunks = [record for record in records if record["stage"] == "chunk"]
    assert sorted(record["doc_name"] for record in chunks) == [
        "DOC_A_2023_10K",
        "DOC_B_2023_10K",
    ]
    assert all(record["chunks"] == 2 for record in chunks)  # the fixture's two-page yield
    # the chunk log names the ACTIVE embedding model the tokens were budgeted against
    from rag_core.config import load_config

    active_model = load_config("default")["embeddings"]["model"]
    assert all(record["tokenizer"] == str(active_model) for record in chunks)
    assert all(record["latency_ms"] >= 0 for record in chunks)
