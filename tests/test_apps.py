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


def _replace(parsed, doc_name):
    """A ParsedFiling variant under another doc_name (fixture reuse across Filings)."""
    import dataclasses

    return dataclasses.replace(parsed, doc_name=doc_name)


def _empty_fetch(doc_names):
    """A FetchReport for an already-fetched playlist: nothing to download."""
    from rag_core.parsing import FetchReport

    return FetchReport(
        doc_names=list(doc_names),
        fetched=[],
        already_present=list(doc_names),
        missing_doc_link=[],
        errors=[],
    )


def test_worker_ingest_help_advertises_the_command_surface():
    result = run("apps.worker", "ingest", "--help")

    assert result.returncode == 0
    assert "--limit" in result.stdout
    assert "--prune" in result.stdout
    assert "docs_active" in result.stdout or "alias" in result.stdout


def test_worker_ingest_argv_defaults():
    from apps.worker.__main__ import build_parser

    args = build_parser().parse_args(["ingest"])

    assert args.config == "default"
    assert args.limit is None  # the default runs the FULL doc-selection list
    assert args.prune is False


def test_worker_ingest_run_is_logged_and_idempotent_offline(
    tmp_path, monkeypatch, unit_parsed_filing
):
    """run_ingest over the fake client + fake embedder seams; no docker, no network."""
    import argparse
    import json

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.test_ingest import FakeClient, NoopEmbedder
    from tests.unit_filing import WordTokenizer

    (tmp_path / "playlist.txt").write_text("UNIT_2023_10K\nDOC_B_2023_10K\n", encoding="utf-8")
    monkeypatch.setattr(worker, "DOC_SELECTION_LIST", tmp_path / "playlist.txt")
    monkeypatch.setattr(worker, "INGEST_RESULTS_DIR", tmp_path / "results" / "ingest")
    monkeypatch.setattr(worker, "QdrantClient", lambda **_: FakeClient())
    monkeypatch.setattr(
        worker.embeddings,
        "embeddings_from_config",
        lambda config: NoopEmbedder(),
    )
    monkeypatch.setattr(worker.embeddings, "probe_endpoint", lambda embedder, **_: {"probe": True})
    monkeypatch.setattr(worker.parsing, "fetch_pdfs", lambda names, **_: _empty_fetch(names))
    monkeypatch.setattr(
        worker.parsing,
        "parse_filing",
        lambda name, **_: _replace(unit_parsed_filing, name),
    )
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kwargs: WordTokenizer()
    )

    worker.run_ingest(
        argparse.Namespace(command="ingest", config="default", limit=None, prune=False)
    )
    configure_run_logging(None)

    # stage logs landed under results/ingest/ with the contractual stage names
    records = [
        json.loads(line)
        for line in (tmp_path / "results" / "ingest" / "stage_logs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    stages = {record["stage"] for record in records}
    assert {"fetch", "parse", "chunk", "embed", "upsert", "alias", "ingest"} <= stages

    # the run record carries the counts the idempotency proof builds on
    run_record = json.loads(
        (tmp_path / "results" / "ingest" / "last_run.json").read_text(encoding="utf-8")
    )
    assert run_record["point_count_after"] == 4  # two chunks per Filing
    assert run_record["point_count_before"] == 0
    assert run_record["alias_published"] is True  # a FULL run publishes docs_active


def test_worker_ingest_run_with_limit_never_prunes_or_publishes(
    tmp_path, monkeypatch, unit_parsed_filing
):
    import argparse

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.test_ingest import FakeClient, NoopEmbedder
    from tests.unit_filing import WordTokenizer

    (tmp_path / "playlist.txt").write_text("UNIT_2023_10K\nDOC_B_2023_10K\n", encoding="utf-8")
    monkeypatch.setattr(worker, "DOC_SELECTION_LIST", tmp_path / "playlist.txt")
    monkeypatch.setattr(worker, "INGEST_RESULTS_DIR", tmp_path / "results" / "ingest")
    client = FakeClient()
    monkeypatch.setattr(worker, "QdrantClient", lambda **_: client)
    monkeypatch.setattr(worker.embeddings, "embeddings_from_config", lambda config: NoopEmbedder())
    monkeypatch.setattr(worker.embeddings, "probe_endpoint", lambda embedder, **_: {"probe": True})
    monkeypatch.setattr(worker.parsing, "fetch_pdfs", lambda names, **_: _empty_fetch(names))
    monkeypatch.setattr(
        worker.parsing,
        "parse_filing",
        lambda name, **_: _replace(unit_parsed_filing, name),
    )
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kwargs: WordTokenizer()
    )

    worker.run_ingest(
        argparse.Namespace(command="ingest", config="default", limit=1, prune=False)
    )
    configure_run_logging(None)

    assert client.alias_ops == []  # limited run publishes nothing
    assert client.deletes == []  # limited run prunes nothing


def test_worker_ingest_sizes_the_collection_from_config_dimensions(
    tmp_path, monkeypatch, unit_parsed_filing
):
    """The collection's dense size is config embeddings.dimensions — never a hardcoded dim."""
    import argparse
    import json

    from apps.worker import __main__ as worker
    from rag_core import ingest
    from rag_core.logging_setup import configure_run_logging
    from tests.test_ingest import FakeClient, NoopEmbedder
    from tests.unit_filing import WordTokenizer

    class HostedConfig(dict):
        name = "hosted"

    config = HostedConfig(
        embeddings={
            "base_url": "https://openrouter.example/api/v1",
            "model": "openai/text-embedding-3-small",
            "dimensions": 1536,
            "batch_size": 64,
            "tokenizer": None,
            "api_key_env": None,
            "sparse": {"model": "Qdrant/bm25", "requires_idf": True},
        },
        store={"url": "http://localhost:6333", "alias": "docs_active", "upsert_batch_size": 64},
        parsing=None,
    )
    monkeypatch.setattr(worker, "load_config", lambda _name: config)
    (tmp_path / "playlist.txt").write_text("UNIT_2023_10K\n", encoding="utf-8")
    monkeypatch.setattr(worker, "DOC_SELECTION_LIST", tmp_path / "playlist.txt")
    monkeypatch.setattr(worker, "INGEST_RESULTS_DIR", tmp_path / "results" / "ingest")
    client = FakeClient()
    monkeypatch.setattr(worker, "QdrantClient", lambda **_: client)
    monkeypatch.setattr(worker.embeddings, "embeddings_from_config", lambda config: NoopEmbedder())
    monkeypatch.setattr(worker.embeddings, "probe_endpoint", lambda embedder, **_: {"probe": True})
    monkeypatch.setattr(worker.parsing, "fetch_pdfs", lambda names, **_: _empty_fetch(names))
    monkeypatch.setattr(
        worker.parsing, "parse_filing", lambda name, **_: _replace(unit_parsed_filing, name)
    )
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kwargs: WordTokenizer()
    )

    worker.run_ingest(
        argparse.Namespace(command="ingest", config="hosted", limit=None, prune=False)
    )
    configure_run_logging(None)

    created = client.collections["docs_openai_text_embedding_3_small_v1"]
    dense = created["vectors_config"][ingest.DENSE_VECTOR_NAME]
    assert dense.size == 1536  # exactly what config asked for
    run_record = json.loads(
        (tmp_path / "results" / "ingest" / "last_run.json").read_text(encoding="utf-8")
    )
    assert run_record["collection"] == "docs_openai_text_embedding_3_small_v1"


def test_worker_alias_switches_the_target_without_reingest(tmp_path, monkeypatch, capsys):
    import argparse
    import json

    from qdrant_client import models as qmodels

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.test_ingest import FakeClient

    monkeypatch.setattr(worker, "INGEST_RESULTS_DIR", tmp_path / "results" / "ingest")
    client = FakeClient()
    client.aliases = [
        qmodels.AliasDescription(alias_name="docs_active", collection_name="docs_real_v1")
    ]
    monkeypatch.setattr(worker, "QdrantClient", lambda **_: client)

    worker.run_alias(
        argparse.Namespace(command="alias", config="default", collection="docs_scratch_v1")
    )
    configure_run_logging(None)

    assert client.aliases[0].collection_name == "docs_scratch_v1"  # switched, no re-ingest
    assert "docs_scratch_v1" in capsys.readouterr().out

    # and the stage log carries the swap
    records = [
        json.loads(line)
        for line in (tmp_path / "results" / "ingest" / "stage_logs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(record["stage"] == "alias_control" for record in records)


def test_worker_alias_without_collection_prints_the_current_target(tmp_path, monkeypatch, capsys):
    import argparse

    from qdrant_client import models as qmodels

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging
    from tests.test_ingest import FakeClient

    monkeypatch.setattr(worker, "INGEST_RESULTS_DIR", tmp_path / "results" / "ingest")
    client = FakeClient()
    client.aliases = [
        qmodels.AliasDescription(alias_name="docs_active", collection_name="docs_real_v1")
    ]
    monkeypatch.setattr(worker, "QdrantClient", lambda **_: client)

    worker.run_alias(argparse.Namespace(command="alias", config="default", collection=None))
    configure_run_logging(None)

    assert client.alias_ops == []  # read-only listing
    assert "docs_real_v1" in capsys.readouterr().out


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
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kwargs: WordTokenizer()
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
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kwargs: WordTokenizer()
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


def test_cli_ask_help_advertises_the_ticket_flags():
    result = run("apps.cli", "ask", "--help")

    assert result.returncode == 0
    assert "--mode" in result.stdout
    assert "--top-k" in result.stdout
    assert "--rerank" in result.stdout
    assert "--show-chunks" in result.stdout


def test_cli_ask_argv_defaults():
    from apps.cli.__main__ import build_parser

    args = build_parser().parse_args(["ask", "What is the FY2023 quick ratio?"])

    assert args.question == "What is the FY2023 quick ratio?"
    assert args.config == "default"
    assert args.mode == "dense"  # the ticket's default mode
    assert args.top_k is None  # config decides
    assert args.rerank is False  # OFF by default
    assert args.show_chunks is False


def test_cli_ask_argv_mode_hybrid_and_top_k():
    from apps.cli.__main__ import build_parser

    args = build_parser().parse_args(["ask", "q", "--mode", "hybrid", "--top-k", "5"])

    assert args.mode == "hybrid"
    assert args.top_k == 5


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
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kwargs: WordTokenizer()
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
    # the chunk log names the tokenizer the tokens were budgeted against — the
    # config's chunking tokenizer spec (the ACTIVE embedding model's own)
    from apps.worker.__main__ import tokenizer_spec
    from rag_core.config import load_config

    tokenizer = tokenizer_spec(load_config("default"))
    assert all(record["tokenizer"] == tokenizer for record in chunks)
    assert all(record["latency_ms"] >= 0 for record in chunks)


def test_worker_digest_run_writes_the_digest_artifact_and_stage_logs(
    tmp_path, monkeypatch, unit_parsed_filing, capsys
):
    """`python -m apps.worker digest` — offline probe over canned eval set + parse cache."""
    import argparse
    import dataclasses
    import json

    from apps.worker import __main__ as worker
    from rag_core.logging_setup import configure_run_logging

    questions = [
        {
            "financebench_id": "financebench_id_unit",
            "doc_name": "UNIT_2023_10K",
            "question_type": "domain-relevant",
            "evidence": [
                {
                    "doc_name": "UNIT_2023_10K",
                    "evidence_page_num": 0,
                    "evidence_text": "Cash and cash equivalents were 689 million dollars.",
                    "evidence_text_full_page": (
                        "Cash and cash equivalents were 689 million dollars."
                    ),
                }
            ],
        }
    ]
    eval_set = tmp_path / "eval_set.json"
    eval_set.write_text(json.dumps(questions), encoding="utf-8")
    cache_dir = tmp_path / "parse_cache"
    cache_dir.mkdir()
    cache_entry = cache_dir / "UNIT_2023_10K-abcdef1234567890-docling-1.0.0.json"
    cache_entry.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(worker.selection, "EVAL_SET_PATH", eval_set)
    monkeypatch.setattr(worker.parsing, "PARSE_CACHE_DIR", cache_dir)

    def fake_parse_filing(doc_name, **_):
        # a cache hit: the probe re-parses nothing, `cached: true` flows everywhere
        return dataclasses.replace(unit_parsed_filing, doc_name=doc_name, cached=True)

    monkeypatch.setattr(worker.parsing, "parse_filing", fake_parse_filing)

    results_dir = tmp_path / "results" / "page-offset"
    worker.run_digest(
        argparse.Namespace(
            command="digest", config="default", sample_size=10, results_dir=str(results_dir)
        )
    )
    configure_run_logging(None)

    digest = (results_dir / "digest.md").read_text(encoding="utf-8")
    assert "gold_page_offset = 1" in digest  # the config value under probe
    assert "### financebench_id_unit — UNIT_2023_10K (domain-relevant)" in digest
    assert "gold page(s) (0-indexed): 0" in digest  # THE page-0 headline case in the sample
    assert "served = gold + 1" in digest  # the explicit overall verdict line
    assert "| financebench_id_unit |" in digest  # the per-Question verdict table
    assert "cache hit" in digest

    records = [
        json.loads(line)
        for line in (results_dir / "stage_logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    digest_records = [record for record in records if record["stage"] == "digest"]
    assert digest_records[0]["financebench_id"] == "financebench_id_unit"
    assert digest_records[0]["cached"] is True
    assert digest_records[0]["gold_pages"] == [0]
    verdict_record = next(record for record in records if record["stage"] == "digest_verdict")
    assert "served = gold + 1" in verdict_record["verdict"]
    assert verdict_record["page_zero_question_ids"] == ["financebench_id_unit"]

    printed = capsys.readouterr().out
    assert "financebench_id_unit" in printed and "served = gold + 1" in printed


def test_worker_digest_help_and_argv_defaults():
    result = run("apps.worker", "digest", "--help")

    assert result.returncode == 0
    assert "gold" in result.stdout and "verdict" in result.stdout

    from apps.worker.__main__ import build_parser

    args = build_parser().parse_args(["digest"])
    assert args.config == "default"
    assert args.sample_size == 10
    assert args.results_dir == "results/page-offset"


CANNED_ANSWER_PIPELINE = {
    "question": "What is AMCOR's FY2023 quick ratio?",
    "answer": "The FY2023 quick ratio is 0.69 times [1], up from 0.67 times in FY2022 [2].",
    "insufficient": False,
    "citations": [
        {"n": 1, "doc_name": "AMCOR_2023_10K", "page": 57, "chunk_hash": "hash-a"},
        {"n": 2, "doc_name": "AMCOR_2023_10K", "page": 58, "chunk_hash": "hash-b"},
    ],
    "sources": [
        {
            "rank": 1,
            "score": 0.81,
            "doc_name": "AMCOR_2023_10K",
            "page": 57,
            "section_path": ["Item 8", "Statements"],
            "chunk_hash": "hash-a",
            "text": "Quick ratio numerator: current assets 8,517 minus inventories 6,076.",
        },
        {
            "rank": 2,
            "score": 0.74,
            "doc_name": "AMCOR_2023_10K",
            "page": 58,
            "section_path": ["Item 8"],
            "chunk_hash": "hash-b",
            "text": "Current liabilities 3,530 at FY2023 close.",
        },
    ],
    "mode": "dense",
    "top_k": 8,
    "reranked": False,
    "config": "default",
    "model": "nvidia/nemotron-3.5-super-vl:free",
    "timings": {"retrieve_ms": 20.0, "rerank_ms": None, "generate_ms": 900.0},
}


def test_cli_ask_run_prints_answer_and_writes_last_answer(tmp_path, monkeypatch, capsys):
    """run_ask over the pipeline seam: artifact written, answer printed, chunk lines shown."""
    import argparse
    import json

    from apps.cli import __main__ as cli
    from rag_core.logging_setup import configure_run_logging

    answer_obj = pipeline_answer_from_record(CANNED_ANSWER_PIPELINE)
    monkeypatch.setattr(cli, "ASK_RESULTS_DIR", tmp_path / "results" / "ask")
    monkeypatch.setattr(cli.pipeline, "answer", lambda *_, **__: answer_obj)

    cli.run_ask(
        argparse.Namespace(
            question=CANNED_ANSWER_PIPELINE["question"],
            config="default",
            mode="dense",
            top_k=None,
            rerank=False,
            show_chunks=True,
        )
    )
    configure_run_logging(None)

    printed = capsys.readouterr().out
    assert CANNED_ANSWER_PIPELINE["answer"] in printed  # the answer leads the output
    # --show-chunks lines: rank, score, doc_name, served page, snippet
    chunk_lines = [line for line in printed.splitlines() if line.startswith("[ 1]")]
    assert len(chunk_lines) == 1
    assert "0.8100" in chunk_lines[0]
    assert "AMCOR_2023_10K" in chunk_lines[0] and "p57" in chunk_lines[0]
    assert "Quick ratio numerator" in chunk_lines[0]

    artifact = json.loads(
        (tmp_path / "results" / "ask" / "last_answer.json").read_text(encoding="utf-8")
    )
    assert artifact["question"] == CANNED_ANSWER_PIPELINE["question"]
    assert artifact["answer"] == CANNED_ANSWER_PIPELINE["answer"]
    assert artifact["citations"] == CANNED_ANSWER_PIPELINE["citations"]
    assert artifact["sources"][0]["rank"] == 1
    assert artifact["timings"]["generate_ms"] == 900.0

    records = [
        json.loads(line)
        for line in (tmp_path / "results" / "ask" / "stage_logs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    ask_record = next(record for record in records if record["stage"] == "ask")
    assert ask_record["config"] == "default"
    assert ask_record["mode"] == "dense"
    assert ask_record["citations"] == 2


def test_cli_ask_run_passes_the_rerank_force_through_to_the_pipeline(
    tmp_path, monkeypatch, capsys
):
    """--rerank reaches pipeline.answer as the force; the config-off flag alone stays None."""
    import argparse

    from apps.cli import __main__ as cli
    from rag_core.logging_setup import configure_run_logging

    seen_kwargs = {}
    answer_obj = pipeline_answer_from_record(CANNED_ANSWER_PIPELINE)

    def recording_answer(question, config, **kwargs):
        seen_kwargs["question"] = question
        seen_kwargs["kwargs"] = kwargs
        return answer_obj

    monkeypatch.setattr(cli, "ASK_RESULTS_DIR", tmp_path / "results" / "ask")
    monkeypatch.setattr(cli.pipeline, "answer", recording_answer)
    cli.run_ask(
        argparse.Namespace(
            question="q", config="default", mode="hybrid", top_k=3, rerank=True, show_chunks=False
        )
    )
    configure_run_logging(None)

    assert seen_kwargs["question"] == "q"
    assert seen_kwargs["kwargs"] == {"mode": "hybrid", "top_k": 3, "rerank": True}


def pipeline_answer_from_record(record):
    from rag_core.pipeline import Answer

    return Answer(
        question=record["question"],
        answer=record["answer"],
        insufficient=record["insufficient"],
        citations=record["citations"],
        sources=record["sources"],
        mode=record["mode"],
        top_k=record["top_k"],
        reranked=record["reranked"],
        config=record["config"],
        model=record["model"],
        timings=record["timings"],
    )
