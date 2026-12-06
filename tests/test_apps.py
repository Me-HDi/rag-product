"""Thin apps scaffolding: each app answers to --help and parses the eventual commands."""

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest
from qdrant_client import models as qmodels

from apps.cli import __main__ as cli
from apps.eval.__main__ import build_parser as eval_parser
from apps.worker import __main__ as worker
from rag_core import ingest
from rag_core.config import load_config
from rag_core.logging_setup import configure_run_logging
from rag_core.parsing import FetchReport
from rag_core.pipeline import Answer
from tests.conftest import REPO_ROOT
from tests.test_ingest import FakeClient, NoopEmbedder
from tests.unit_filing import WordTokenizer

# --- shared seams ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def detach_run_logging():
    """Every run_* attaches a JSONL sink; detach it even when the test fails."""
    yield
    configure_run_logging(None)


def stage_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def empty_fetch(doc_names) -> FetchReport:
    """A FetchReport for an already-fetched playlist: nothing to download."""
    return FetchReport(
        doc_names=list(doc_names),
        fetched=[],
        already_present=list(doc_names),
        missing_doc_link=[],
        errors=[],
    )


@pytest.fixture()
def playlist(tmp_path, monkeypatch):
    """Write the doc-selection list the worker reads: `playlist("DOC_A", "DOC_B")`."""

    def write(*doc_names: str) -> None:
        path = tmp_path / "playlist.txt"
        path.write_text("".join(f"{name}\n" for name in doc_names), encoding="utf-8")
        monkeypatch.setattr(worker, "DOC_SELECTION_LIST", path)

    return write


@pytest.fixture()
def offline_filings(monkeypatch, unit_parsed_filing):
    """Fetch, parse and tokenize stand in offline: every Filing is the unit fixture."""
    monkeypatch.setattr(worker.parsing, "fetch_pdfs", lambda names, **_: empty_fetch(names))
    monkeypatch.setattr(
        worker.parsing,
        "parse_filing",
        lambda name, **_: dataclasses.replace(unit_parsed_filing, doc_name=name),
    )
    monkeypatch.setattr(
        worker.chunking, "resolve_embedding_tokenizer", lambda _spec, **_kw: WordTokenizer()
    )


@pytest.fixture()
def parse_run(tmp_path, monkeypatch, offline_filings):
    """run_parse with results under tmp_path; the sample dump's file identity stubbed."""
    monkeypatch.setattr(worker, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(
        worker.parsing, "pdf_path", lambda doc_name, *, data_dir=None: tmp_path / f"{doc_name}.pdf"
    )
    monkeypatch.setattr(worker.parsing, "file_sha256", lambda _path: "f" * 64)
    monkeypatch.setattr(worker.parsing, "docling_version", lambda: "1.0.0")

    def run(*, limit=None) -> list[dict]:
        worker.run_parse(argparse.Namespace(command="parse", config="default", limit=limit))
        return stage_records(tmp_path / "results" / "stage_logs.jsonl")

    return run


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A FakeClient behind worker.QdrantClient; ingest results under tmp_path."""
    monkeypatch.setattr(worker, "INGEST_RESULTS_DIR", tmp_path / "results" / "ingest")
    client = FakeClient()
    monkeypatch.setattr(worker, "QdrantClient", lambda **_: client)
    return client


@pytest.fixture()
def ingest_run(tmp_path, monkeypatch, store, offline_filings):
    """run_ingest over the fake store + fake embedder seams; no docker, no network."""
    monkeypatch.setattr(worker.embeddings, "embeddings_from_config", lambda _c: NoopEmbedder())
    monkeypatch.setattr(worker.embeddings, "probe_endpoint", lambda _e, **_: {"probe": True})
    results = tmp_path / "results" / "ingest"

    def run(*, config="default", limit=None) -> dict:
        worker.run_ingest(
            argparse.Namespace(command="ingest", config=config, limit=limit, prune=False)
        )
        return json.loads((results / "last_run.json").read_text(encoding="utf-8"))

    return run


# --- the -m entrypoint ------------------------------------------------------------


@pytest.mark.slow
def test_worker_module_entrypoint_answers_help():
    """The one subprocess smoke test: `python -m` wiring works in a fresh interpreter."""
    result = subprocess.run(
        [sys.executable, "-m", "apps.worker", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "ingest" in result.stdout


# --- help surfaces (in-process) ---------------------------------------------------


@pytest.mark.parametrize(
    ("build_parser", "argv", "advertised"),
    [
        pytest.param(worker.build_parser, [], ["select", "parse", "ingest", "alias"], id="worker"),
        pytest.param(worker.build_parser, ["parse"], ["parse cache"], id="worker-parse"),
        pytest.param(worker.build_parser, ["select"], [], id="worker-select"),
        pytest.param(worker.build_parser, ["ingest"], ["--limit", "--prune"], id="worker-ingest"),
        pytest.param(worker.build_parser, ["digest"], ["gold", "verdict"], id="worker-digest"),
        pytest.param(cli.build_parser, [], ["ask"], id="cli"),
        pytest.param(
            cli.build_parser,
            ["ask"],
            ["--mode", "--top-k", "--rerank", "--show-chunks"],
            id="cli-ask",
        ),
        pytest.param(eval_parser, ["run"], ["--limit"], id="eval-run"),
    ],
)
def test_help_advertises_the_command_surface(help_text, build_parser, argv, advertised):
    text = help_text(build_parser, *argv)

    for flag in advertised:
        assert flag in text


def test_worker_ingest_help_names_the_alias(help_text):
    text = help_text(worker.build_parser, "ingest")

    assert "docs_active" in text or "alias" in text


# --- argv defaults ----------------------------------------------------------------


def test_worker_ingest_argv_defaults():
    args = worker.build_parser().parse_args(["ingest"])

    assert args.config == "default"
    assert args.limit is None  # the default runs the FULL doc-selection list
    assert args.prune is False


def test_worker_select_command_is_parsed_without_options():
    args = worker.build_parser().parse_args(["select"])

    assert args.command == "select"


def test_worker_parse_command_is_parsed_without_options():
    args = worker.build_parser().parse_args(["parse"])

    assert args.command == "parse"
    assert args.config == "default"
    assert args.limit is None  # the default runs the full playlist


def test_worker_digest_argv_defaults():
    args = worker.build_parser().parse_args(["digest"])

    assert args.config == "default"
    assert args.sample_size == 10
    assert args.results_dir == "results/page-offset"


def test_cli_ask_argv_defaults():
    args = cli.build_parser().parse_args(["ask", "What is the FY2023 quick ratio?"])

    assert args.question == "What is the FY2023 quick ratio?"
    assert args.config == "default"
    assert args.mode == "dense"  # the default retrieval mode
    assert args.top_k is None  # config decides
    assert args.rerank is False  # OFF by default
    assert args.show_chunks is False


def test_cli_ask_argv_mode_hybrid_and_top_k():
    args = cli.build_parser().parse_args(["ask", "q", "--mode", "hybrid", "--top-k", "5"])

    assert args.mode == "hybrid"
    assert args.top_k == 5


# --- worker ingest ----------------------------------------------------------------


def test_worker_ingest_run_logs_every_contractual_stage(tmp_path, playlist, ingest_run):
    playlist("UNIT_2023_10K", "DOC_B_2023_10K")

    ingest_run()

    records = stage_records(tmp_path / "results" / "ingest" / "stage_logs.jsonl")
    stages = {record["stage"] for record in records}
    assert {"fetch", "parse", "chunk", "embed", "upsert", "alias", "ingest"} <= stages


def test_worker_ingest_full_run_records_counts_and_publishes_the_alias(playlist, ingest_run):
    playlist("UNIT_2023_10K", "DOC_B_2023_10K")

    run_record = ingest_run()

    assert run_record["point_count_before"] == 0
    assert run_record["point_count_after"] == 4  # two chunks per Filing
    assert run_record["alias_published"] is True  # a FULL run publishes docs_active


def test_worker_ingest_run_with_limit_never_prunes_or_publishes(playlist, store, ingest_run):
    playlist("UNIT_2023_10K", "DOC_B_2023_10K")

    ingest_run(limit=1)

    assert store.alias_ops == []  # limited run publishes nothing
    assert store.deletes == []  # limited run prunes nothing


def test_worker_ingest_sizes_the_collection_from_config_dimensions(
    monkeypatch, playlist, store, ingest_run
):
    """The collection's dense size is config embeddings.dimensions — never a hardcoded dim."""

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
    playlist("UNIT_2023_10K")

    run_record = ingest_run(config="hosted")

    created = store.collections["docs_openai_text_embedding_3_small_v1"]
    assert created["vectors_config"][ingest.DENSE_VECTOR_NAME].size == 1536
    assert run_record["collection"] == "docs_openai_text_embedding_3_small_v1"


# --- worker alias -----------------------------------------------------------------


@pytest.fixture()
def aliased_store(store):
    store.aliases = [
        qmodels.AliasDescription(alias_name="docs_active", collection_name="docs_real_v1")
    ]
    return store


def test_worker_alias_switches_the_target_without_reingest(aliased_store, capsys):
    worker.run_alias(
        argparse.Namespace(command="alias", config="default", collection="docs_scratch_v1")
    )

    assert aliased_store.aliases[0].collection_name == "docs_scratch_v1"
    assert "docs_scratch_v1" in capsys.readouterr().out


def test_worker_alias_switch_is_stage_logged(tmp_path, aliased_store):
    worker.run_alias(
        argparse.Namespace(command="alias", config="default", collection="docs_scratch_v1")
    )

    records = stage_records(tmp_path / "results" / "ingest" / "stage_logs.jsonl")
    assert any(record["stage"] == "alias_control" for record in records)


def test_worker_alias_without_collection_prints_the_current_target(aliased_store, capsys):
    worker.run_alias(argparse.Namespace(command="alias", config="default", collection=None))

    assert aliased_store.alias_ops == []  # read-only listing
    assert "docs_real_v1" in capsys.readouterr().out


# --- worker parse -----------------------------------------------------------------


def test_worker_parse_run_limits_the_playlist_to_its_first_n_filings(playlist, parse_run):
    """--limit N keeps the FIRST N entries of the doc-selection list, in playlist order."""
    playlist("DOC_A_2023_10K", "DOC_B_2023_10K", "DOC_C_2023_10K")

    records = parse_run(limit=2)

    fetch = next(record for record in records if record["stage"] == "fetch")
    assert fetch["filings"] == 2
    chunked = [record["doc_name"] for record in records if record["stage"] == "chunk"]
    assert chunked == ["DOC_A_2023_10K", "DOC_B_2023_10K"]


def test_worker_parse_run_prefers_the_pinned_sample_filing(tmp_path, playlist, parse_run):
    """The sample dump targets the pinned sample Filing, not just the first success."""
    playlist("DOC_A_2023_10K", "AMD_2022_10K", "DOC_C_2023_10K")

    parse_run()

    sample = tmp_path / "results" / "sample_AMD_2022_10K.json"
    assert json.loads(sample.read_text(encoding="utf-8"))["doc_name"] == "AMD_2022_10K"


def test_worker_parse_run_fetch_record_names_its_config(playlist, parse_run):
    playlist("DOC_A_2023_10K", "DOC_B_2023_10K")

    records = parse_run()

    fetch = next(record for record in records if record["stage"] == "fetch")
    assert fetch["config"] == "default"
    assert fetch["filings"] == 2


def test_worker_parse_run_logs_one_chunk_record_per_filing(playlist, parse_run):
    playlist("DOC_A_2023_10K", "DOC_B_2023_10K")

    chunks = [record for record in parse_run() if record["stage"] == "chunk"]

    assert sorted(record["doc_name"] for record in chunks) == ["DOC_A_2023_10K", "DOC_B_2023_10K"]
    assert all(record["chunks"] == 2 for record in chunks)  # the fixture's two-page yield
    assert all(record["latency_ms"] >= 0 for record in chunks)


def test_worker_parse_run_chunk_log_names_the_configs_tokenizer(playlist, parse_run):
    """Tokens are budgeted against the config's chunking tokenizer spec."""
    playlist("DOC_A_2023_10K")

    chunks = [record for record in parse_run() if record["stage"] == "chunk"]

    expected = worker.tokenizer_spec(load_config("default"))
    assert [record["tokenizer"] for record in chunks] == [expected]


# --- worker digest ----------------------------------------------------------------

DIGEST_QUESTION = {
    "financebench_id": "financebench_id_unit",
    "doc_name": "UNIT_2023_10K",
    "question_type": "domain-relevant",
    "evidence": [
        {
            "doc_name": "UNIT_2023_10K",
            "evidence_page_num": 0,
            "evidence_text": "Cash and cash equivalents were 689 million dollars.",
            "evidence_text_full_page": "Cash and cash equivalents were 689 million dollars.",
        }
    ],
}


@pytest.fixture()
def digest_run(tmp_path, monkeypatch, unit_parsed_filing, capsys):
    """`apps.worker digest` offline over a canned eval set + a parse-cache hit.

    Returns (results_dir, printed stdout).
    """
    eval_set = tmp_path / "eval_set.json"
    eval_set.write_text(json.dumps([DIGEST_QUESTION]), encoding="utf-8")
    cache_dir = tmp_path / "parse_cache"
    cache_dir.mkdir()
    (cache_dir / "UNIT_2023_10K-abcdef1234567890-docling-1.0.0.json").write_text(
        "{}", encoding="utf-8"
    )
    monkeypatch.setattr(worker.selection, "EVAL_SET_PATH", eval_set)
    monkeypatch.setattr(worker.parsing, "PARSE_CACHE_DIR", cache_dir)
    monkeypatch.setattr(  # a cache hit: the probe re-parses nothing
        worker.parsing,
        "parse_filing",
        lambda name, **_: dataclasses.replace(unit_parsed_filing, doc_name=name, cached=True),
    )
    results_dir = tmp_path / "results" / "page-offset"

    worker.run_digest(
        argparse.Namespace(
            command="digest", config="default", sample_size=10, results_dir=str(results_dir)
        )
    )
    return results_dir, capsys.readouterr().out


def test_worker_digest_writes_the_digest_markdown(digest_run):
    results_dir, _ = digest_run

    digest = (results_dir / "digest.md").read_text(encoding="utf-8")

    assert "gold_page_offset = 1" in digest  # the config value under probe
    assert "### financebench_id_unit — UNIT_2023_10K (domain-relevant)" in digest
    assert "gold page(s) (0-indexed): 0" in digest  # the page-0 headline case
    assert "served = gold + 1" in digest  # the explicit overall verdict line
    assert "| financebench_id_unit |" in digest  # the per-Question verdict table
    assert "cache hit" in digest


def test_worker_digest_stage_logs_each_question(digest_run):
    results_dir, _ = digest_run

    records = stage_records(results_dir / "stage_logs.jsonl")

    digest_record = next(record for record in records if record["stage"] == "digest")
    assert digest_record["financebench_id"] == "financebench_id_unit"
    assert digest_record["cached"] is True
    assert digest_record["gold_pages"] == [0]


def test_worker_digest_stage_logs_the_verdict(digest_run):
    results_dir, _ = digest_run

    records = stage_records(results_dir / "stage_logs.jsonl")

    verdict = next(record for record in records if record["stage"] == "digest_verdict")
    assert "served = gold + 1" in verdict["verdict"]
    assert verdict["page_zero_question_ids"] == ["financebench_id_unit"]


def test_worker_digest_prints_the_verdict(digest_run):
    _, printed = digest_run

    assert "financebench_id_unit" in printed
    assert "served = gold + 1" in printed


# --- cli ask ----------------------------------------------------------------------

CANNED_ANSWER = Answer(
    question="What is AMCOR's FY2023 quick ratio?",
    answer="The FY2023 quick ratio is 0.69 times [1], up from 0.67 times in FY2022 [2].",
    insufficient=False,
    citations=[
        {"n": 1, "doc_name": "AMCOR_2023_10K", "page": 57, "chunk_hash": "hash-a"},
        {"n": 2, "doc_name": "AMCOR_2023_10K", "page": 58, "chunk_hash": "hash-b"},
    ],
    sources=[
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
    mode="dense",
    top_k=8,
    reranked=False,
    config="default",
    model="serving-model",
    timings={"retrieve_ms": 20.0, "rerank_ms": None, "generate_ms": 900.0},
)


@pytest.fixture()
def ask_results(tmp_path, monkeypatch) -> Path:
    results = tmp_path / "results" / "ask"
    monkeypatch.setattr(cli, "ASK_RESULTS_DIR", results)
    return results


@pytest.fixture()
def ask_run(monkeypatch, ask_results, capsys):
    """run_ask with --show-chunks over the canned pipeline answer: returns stdout."""
    monkeypatch.setattr(cli.pipeline, "answer", lambda *_, **__: CANNED_ANSWER)
    cli.run_ask(
        argparse.Namespace(
            question=CANNED_ANSWER.question,
            config="default",
            mode="dense",
            top_k=None,
            rerank=False,
            show_chunks=True,
        )
    )
    return capsys.readouterr().out


def test_cli_ask_prints_the_answer(ask_run):
    assert CANNED_ANSWER.answer in ask_run


def test_cli_ask_show_chunks_prints_rank_score_doc_page_and_snippet(ask_run):
    chunk_lines = [line for line in ask_run.splitlines() if line.startswith("[ 1]")]

    assert len(chunk_lines) == 1
    line = chunk_lines[0]
    assert "0.8100" in line
    assert "AMCOR_2023_10K" in line and "p57" in line
    assert "Quick ratio numerator" in line


def test_cli_ask_writes_the_last_answer_artifact(ask_run, ask_results):
    artifact = json.loads((ask_results / "last_answer.json").read_text(encoding="utf-8"))

    assert artifact["question"] == CANNED_ANSWER.question
    assert artifact["answer"] == CANNED_ANSWER.answer
    assert artifact["citations"] == CANNED_ANSWER.citations
    assert artifact["sources"][0]["rank"] == 1
    assert artifact["timings"]["generate_ms"] == 900.0


def test_cli_ask_stage_logs_the_request(ask_run, ask_results):
    records = stage_records(ask_results / "stage_logs.jsonl")

    ask_record = next(record for record in records if record["stage"] == "ask")
    assert (ask_record["config"], ask_record["mode"], ask_record["citations"]) == (
        "default",
        "dense",
        2,
    )


def test_cli_ask_run_passes_the_rerank_force_through_to_the_pipeline(monkeypatch, ask_results):
    """--rerank reaches pipeline.answer as the force; the config-off flag alone stays None."""
    seen = {}

    def recording_answer(question, config, **kwargs):
        seen.update(question=question, kwargs=kwargs)
        return CANNED_ANSWER

    monkeypatch.setattr(cli.pipeline, "answer", recording_answer)

    cli.run_ask(
        argparse.Namespace(
            question="q", config="default", mode="hybrid", top_k=3, rerank=True, show_chunks=False
        )
    )

    assert seen == {"question": "q", "kwargs": {"mode": "hybrid", "top_k": 3, "rerank": True}}
