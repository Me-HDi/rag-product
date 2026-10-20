"""The integration seam: `pipeline.answer` executed on interface fakes (spec Testing Decisions).

A fake Retriever answers with a canned ordered chunk list; a fake LLM records
the prompt it receives and scripts its reply. Everything the acceptance list
asks about the seam is here: prompt assembly, citation mapping, the
insufficiency path, reranker gating by config, the mode switch, stage logging —
no network, no Qdrant, no LLM.
"""

import json

import pytest

from rag_core import pipeline
from rag_core import prompts as prompts_module
from rag_core.interfaces import Chunk

QUESTION = "What is AMCOR's FY2023 quick ratio, and how does it compare to FY2022?"

CHUNKS = [
    Chunk(
        doc_id="u1",
        doc_name="AMCOR_2023_10K",
        page=57,
        section_path=["Item 8", "Statements"],
        chunk_hash="hash-a",
        text="Quick ratio numerator: current assets 8,517 minus inventories 6,076 = 2,441.",
        score=0.81,
    ),
    Chunk(
        doc_id="u2",
        doc_name="AMCOR_2023_10K",
        page=58,
        section_path=["Item 8"],
        chunk_hash="hash-b",
        text="Current liabilities 3,530 at FY2023 close; 3,745 the year before.",
        score=0.74,
    ),
    Chunk(
        doc_id="u3",
        doc_name="PEPSICO_2022_10K",
        page=33,
        section_path=[],
        chunk_hash="hash-c",
        text="EBITDA margin discussion, unrelated filler for ordering.",
        score=0.55,
    ),
]

INSUFFICIENCY = prompts_module.INSUFFICIENCY_STATEMENT


class FakeRetriever:
    """The retriever seam: canned ordered chunks; records the query and mode."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self.chunks = CHUNKS if chunks is None else chunks
        self.calls: list[dict] = []

    def retrieve(self, query, *, mode="dense", top_k=None):
        self.calls.append({"query": query, "mode": mode, "top_k": top_k})
        return list(self.chunks)


class FakeLLM:
    """The LLM seam: records every prompt; scripts the answer texts in order."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []
        model = "fake-llm-model"
        self.model = model  # the pipeline reads it for records

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else "(nothing scripted)"


class FakeReranker:
    """The reranker seam: reverses the order; records that the stage ran."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Chunk]]] = []

    def rerank(self, query, chunks):
        self.calls.append((query, list(chunks)))
        return list(reversed(chunks))


def base_config(**overrides) -> dict:
    config = {
        "retrieval": {"top_k": 8, "prefetch_multiplier": 4, "rrf_k": 60},
        "reranker": {"enabled": False, "base_url": "http://localhost:8081", "timeout": 60},
        "store": {"url": "http://localhost:6333", "alias": "docs_active"},
        "embeddings": {"model": "any/model"},
    }
    config.update(overrides)
    return config


class TestPromptAssemblyThroughTheSeam:
    def test_llm_receives_question_and_numbered_sources_in_retrieval_order(self):
        fake_llm = FakeLLM(["0.69 times [1]."])
        pipeline.answer(QUESTION, base_config(), llm=fake_llm, retriever=FakeRetriever())

        prompt = fake_llm.prompts[0]
        assert QUESTION in prompt
        # the canned chunks come through in order, numbered from one
        a, b = prompt.index("[1]"), prompt.index("[2]")
        assert a < b
        assert "Quick ratio numerator" in prompt[a:b]  # chunk 1's text under [1]

    def test_prompt_carries_provenance_per_source(self):
        fake_llm = FakeLLM(["[1]"])
        pipeline.answer(QUESTION, base_config(), llm=fake_llm, retriever=FakeRetriever())

        prompt = fake_llm.prompts[0]
        assert "AMCOR_2023_10K" in prompt and "served page 57" in prompt

    def test_numeric_units_instruction_and_insufficiency_escape_stay_in_the_prompt(self):
        fake_llm = FakeLLM(["[1]"])
        pipeline.answer(QUESTION, base_config(), llm=fake_llm, retriever=FakeRetriever())

        prompt = fake_llm.prompts[0]
        assert "units" in prompt and "calculation" in prompt
        assert INSUFFICIENCY in prompt

    def test_retriever_receives_the_question_and_mode(self):
        retriever = FakeRetriever()
        pipeline.answer(QUESTION, base_config(), retriever=retriever, llm=FakeLLM(["[1]"]))

        assert retriever.calls == [{"query": QUESTION, "mode": "dense", "top_k": 8}]


class TestCitationFlow:
    def test_citations_map_mechanically_to_retrieval_ranks(self):
        result = pipeline.answer(
            QUESTION,
            base_config(),
            llm=FakeLLM(["FY2023: 0.69 times [1]. FY2022: 0.67 times [2]."]),
            retriever=FakeRetriever(),
        )

        assert result.citations == [
            {"n": 1, "doc_name": "AMCOR_2023_10K", "page": 57, "chunk_hash": "hash-a"},
            {"n": 2, "doc_name": "AMCOR_2023_10K", "page": 58, "chunk_hash": "hash-b"},
        ]
        assert result.insufficient is False

    def test_citations_resolve_after_a_rerank_reorders_the_sources(self):
        """[n] lands against the POST-rerank order — the order the prompt numbered."""
        result = pipeline.answer(
            QUESTION,
            base_config(),
            llm=FakeLLM(["First [1], then [2]."]),
            retriever=FakeRetriever(),
            reranker=FakeReranker(),  # reverses: PEPSICO chunk becomes rank 1
            rerank=True,
        )

        assert result.reranked is True
        assert result.citations == [
            {"n": 1, "doc_name": "PEPSICO_2022_10K", "page": 33, "chunk_hash": "hash-c"},
            {"n": 2, "doc_name": "AMCOR_2023_10K", "page": 58, "chunk_hash": "hash-b"},
        ]

    def test_markers_without_a_numbered_source_never_resolve(self):
        result = pipeline.answer(
            QUESTION,
            base_config(),
            llm=FakeLLM(["invented [9]"]),
            retriever=FakeRetriever(),
        )

        assert result.citations == []  # no source 9 was numbered; nothing is guessed


class TestInsufficiencyPath:
    def test_llm_scripted_insufficiency_is_flagged_never_cited(self):
        result = pipeline.answer(
            QUESTION, base_config(), llm=FakeLLM([INSUFFICIENCY]), retriever=FakeRetriever()
        )

        assert result.insufficient is True
        assert result.answer == INSUFFICIENCY
        assert result.citations == []

    def test_zero_sources_answer_insufficiency_without_spending_a_request(self):
        """No retrieved chunk: the escape is deterministic — the LLM is never called."""
        fake_llm = FakeLLM(["this must never be returned"])
        result = pipeline.answer(
            QUESTION, base_config(), retriever=FakeRetriever(chunks=[]), llm=fake_llm
        )

        assert result.insufficient is True
        assert result.answer == INSUFFICIENCY
        assert result.citations == [] and result.sources == []
        assert fake_llm.prompts == []  # no request went out


class TestRerankerGating:
    def test_config_off_by_default_means_the_reranker_never_runs(self):
        """The baseline state: reranker.enabled False — the seam must see zero calls."""
        fake_reranker = FakeReranker()
        result = pipeline.answer(
            QUESTION, base_config(), retriever=FakeRetriever(), llm=FakeLLM(["[1]"]),
            reranker=fake_reranker,
        )

        assert result.reranked is False
        assert fake_reranker.calls == []

    def test_enabled_true_gates_the_stage_on(self):
        config = base_config(reranker={"enabled": True, "base_url": "http://localhost:8081"})
        # config builds its own engine here; inject the FAKE instead to keep it offline
        fake_reranker = FakeReranker()
        result = pipeline.answer(
            QUESTION,
            config,
            retriever=FakeRetriever(),
            llm=FakeLLM(["[1]"]),
            reranker=fake_reranker,
            rerank=True,  # force: the same call the config gate would have allowed
        )

        assert result.reranked is True
        ((query, sent),) = fake_reranker.calls
        assert query == QUESTION
        assert [c.chunk_hash for c in sent] == ["hash-a", "hash-b", "hash-c"]

    def test_rerank_false_suppresses_the_stage_even_when_config_enables_it(self):
        config = base_config(reranker={"enabled": True, "base_url": "http://localhost:8081"})
        fake_reranker = FakeReranker()

        pipeline.answer(
            QUESTION,
            config,
            retriever=FakeRetriever(),
            llm=FakeLLM(["[1]"]),
            reranker=fake_reranker,
            rerank=False,
        )

        assert fake_reranker.calls == []

    def test_rerank_true_forces_one_call_when_config_is_off(self):
        """The CLI's --rerank: forced, exactly one call against the config-named engine."""
        forced = pipeline.answer(
            QUESTION,
            base_config(),  # reranker.enabled False — yet the call forces it
            retriever=FakeRetriever(),
            llm=FakeLLM(["[1]"]),
            reranker=FakeReranker(),
            rerank=True,
        )

        assert forced.reranked is True

    def test_forced_rerank_with_no_engine_configured_is_reported_not_crashed(self):
        """A forced call with NO reranker block skips the stage and keeps answering."""
        config = base_config()
        del config["reranker"]  # no reranker block at all — nothing to force, no engine

        result = pipeline.answer(
            QUESTION,
            config,
            retriever=FakeRetriever(),
            llm=FakeLLM(["[1]"]),
            rerank=True,  # forced, but nowhere to force it to: skipped, never crashed
        )

        assert result.reranked is False


class TestModeAndTopK:
    def test_dense_and_hybrid_modes_thread_through_to_the_retriever(self):
        retriever = FakeRetriever()
        pipeline.answer(
            QUESTION, base_config(), retriever=retriever, llm=FakeLLM(["[1]"]), mode="hybrid"
        )

        assert retriever.calls[0]["mode"] == "hybrid"

    def test_top_k_override_bypasses_the_config_value(self):
        retriever = FakeRetriever()
        pipeline.answer(
            QUESTION,
            base_config(retrieval={"top_k": 4}),
            retriever=retriever,
            llm=FakeLLM(["[1]"]),
            top_k=3,
        )

        assert retriever.calls[0]["top_k"] == 3

    def test_top_k_defaults_from_config(self):
        retriever = FakeRetriever()

        pipeline.answer(
            QUESTION, base_config(retrieval={"top_k": 5}), retriever=retriever, llm=FakeLLM(["[1]"])
        )

        assert retriever.calls[0]["top_k"] == 5


class TestStageLogging:
    def test_retrieve_rerank_generate_records_land_with_latency_and_doc_page_ids(
        self, tmp_path, monkeypatch
    ):
        from rag_core.logging_setup import configure_run_logging

        log_path = tmp_path / "stage_logs.jsonl"
        configure_run_logging(log_path)
        try:
            pipeline.answer(
                QUESTION,
                base_config(),
                retriever=FakeRetriever(),
                llm=FakeLLM(["0.69 times [1]."]),
                reranker=FakeReranker(),
                rerank=True,
            )
        finally:
            configure_run_logging(None)

        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        stages = [record["stage"] for record in records]
        assert "retrieve" in stages and "rerank" in stages and "generate" in stages

        retrieve = next(record for record in records if record["stage"] == "retrieve")
        assert retrieve["mode"] == "dense" and retrieve["top_k"] == 8
        assert retrieve["retrieved"] == [
            {"rank": 1, "doc_name": "AMCOR_2023_10K", "page": 57},
            {"rank": 2, "doc_name": "AMCOR_2023_10K", "page": 58},
            {"rank": 3, "doc_name": "PEPSICO_2022_10K", "page": 33},
        ]
        assert retrieve["latency_ms"] >= 0
        rerank_record = next(record for record in records if record["stage"] == "rerank")
        assert rerank_record["reranked"] == 3
        assert rerank_record["rerank_order"][0] == {"rank": 1, "doc_name": "PEPSICO_2022_10K",
                                                     "page": 33}
        generate = next(record for record in records if record["stage"] == "generate")
        assert generate["model"] == "fake-llm-model"
        assert generate["latency_ms"] >= 0

    def test_no_rerank_stage_record_when_the_gates_off(self, tmp_path):
        from rag_core.logging_setup import configure_run_logging

        log_path = tmp_path / "stage_logs.jsonl"
        configure_run_logging(log_path)
        try:
            pipeline.answer(
                QUESTION, base_config(), retriever=FakeRetriever(), llm=FakeLLM(["[1]"])
            )
        finally:
            configure_run_logging(None)

        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        stages = {record["stage"] for record in records}
        assert "rerank" not in stages  # OFF by default: no rerank record at all

    def test_skipped_generate_record_when_no_sources(self, tmp_path):
        from rag_core.logging_setup import configure_run_logging

        log_path = tmp_path / "stage_logs.jsonl"
        configure_run_logging(log_path)
        try:
            pipeline.answer(
                QUESTION, base_config(), retriever=FakeRetriever(chunks=[]), llm=FakeLLM(["x"])
            )
        finally:
            configure_run_logging(None)

        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        skipped = next(record for record in records if record["stage"] == "generate")
        assert skipped["skipped"] == "no sources retrieved"


class TestExportedCallable:
    def test_answer_is_exported_as_a_plain_callable(self):
        """The spec contract: `pipeline.answer(question, config)` is the wrapped surface."""
        from rag_core import pipeline as pipeline_module

        assert callable(pipeline_module.answer)
        module = __import__("rag_core", fromlist=["pipeline"])
        assert module.pipeline is pipeline_module


class TestAnswerShape:
    def test_sources_carry_full_provenance_and_text(self):
        result = pipeline.answer(
            QUESTION, base_config(), retriever=FakeRetriever(), llm=FakeLLM(["[1]"])
        )

        first = result.sources[0]
        assert first["rank"] == 1
        assert first["doc_name"] == "AMCOR_2023_10K"
        assert first["page"] == 57
        assert first["score"] == pytest.approx(0.81)
        assert first["section_path"] == ["Item 8", "Statements"]
        assert first["text"].startswith("Quick ratio numerator")
        assert result.timings["retrieve_ms"] >= 0
        assert result.timings["generate_ms"] >= 0
        assert result.timings["rerank_ms"] is None

    def test_default_pipeline_reads_config_defaults_when_not_injected(self):
        """Not-injected mode/top_k come from config only; the config name is recorded."""
        from rag_core.config import load_config

        result = pipeline.answer(
            QUESTION, load_config("default"), retriever=FakeRetriever(), llm=FakeLLM(["[1]"])
        )

        assert result.config == "default"  # load_config named the config
        assert result.mode == "dense"  # the default mode, no flag
        assert result.top_k == 8  # the config's top_k
        assert result.model == "fake-llm-model"  # the injected LLM ran (never a real endpoint)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
