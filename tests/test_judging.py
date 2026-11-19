"""Ticket 01: the judged suite retooled — bridge, engine, artifacts, pass runner.

All offline: the openai SDK exceptions a judge call can raise are CONSTRUCTED
locally and fed through the bridge (never sent), ragas/instructor are imported
for real (offline-safe imports), and the pass seam is `rag_core.judging.run_judge`
via `rag_core.eval.run_eval(judge=...)` — the judged rail is the runner's BUILT-IN
default (`both`, ticket 02) — with a canned-answer base pass, a replay retriever
fake, and an injected judge engine — the same seams `eval run --judge` wires for
the live path.
"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from instructor.v2.core.errors import InstructorRetryException
from openai import AsyncOpenAI

from rag_core import eval as eval_module
from rag_core import eval_summary, judging, prompts, reporting
from rag_core.config import Config
from rag_core.embeddings import TransportError
from rag_core.interfaces import Chunk
from tests.test_eval import (
    ANSWERS,
    ScriptedAnswer,
    canned_answer,
    make_config,
    source,
    tmp_eval_set,
)

VERDICTS = {"faithfulness": 0.8, "answer_precision": 0.4, "answer_recall": 1.0}

JUDGE_BLOCK = {
    "base_url": "https://openrouter.ai/api",
    "model": "minimax/minimax-m3.1-flash:free",
    "api_key": "test-key",
    "retries": 2,
    "timeout": 5.0,
}


def judge_config() -> Config:
    """A config whose judge block carries its OWN endpoint (never serving.llm's)."""
    return make_config(eval={"judge_llm": dict(JUDGE_BLOCK)})


# --- fakes ---------------------------------------------------------------------


class FakeJudge:
    """Fake judge engine: canned verdicts per row, an exact stop raise when scripted.

    Mirrors the real engine's replay gate: without `retrieved_contexts` (None)
    faithfulness comes back NaN and only the answer metrics carry verdicts.
    """

    def __init__(self, verdicts=None, error=None, error_on_row=None):
        self.model = "fake-judge"
        self.verdicts = dict(verdicts or VERDICTS)
        self.error = error
        self.error_on_row = error_on_row  # 1-based index within the judged order
        self.calls = 0  # rows scored (the real bridge counts HTTP attempts instead)
        self.retries = 0
        self.scored: list[dict[str, Any]] = []

    async def score(self, *, user_input, response, reference, retrieved_contexts=None):
        self.calls += 1
        self.scored.append(
            {
                "user_input": user_input,
                "response": response,
                "reference": reference,
                "retrieved_contexts": retrieved_contexts,
            }
        )
        if self.error is not None and self.error_on_row is not None:
            if self.calls >= self.error_on_row:
                raise self.error
        verdicts = dict(self.verdicts)
        if retrieved_contexts is None:
            verdicts["faithfulness"] = float("nan")  # the engine's gate, mirrored
        return verdicts


def chunks(pairs, *, text=None):
    """Chunk list from (doc, served page) pairs — replay-style fake retrieval."""
    return [
        Chunk(
            doc_id=f"{doc}-{page}",
            doc_name=doc,
            page=page,
            section_path=[],
            chunk_hash=f"{doc}{page}",
            text=(text or f"context {doc} page {page}"),
        )
        for doc, page in pairs
    ]


class ReplayRetriever:
    """Fake `retriever.retrieve` seam: canned Chunk lists by question text."""

    def __init__(self, chunks_by_question):
        self.chunks = chunks_by_question
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, question, *, mode, top_k):
        self.calls.append({"question": question, "mode": mode, "top_k": top_k})
        return list(self.chunks[question])


def base_retriever() -> ReplayRetriever:
    """Chunks matching the canned Answers' sources rank-for-rank (replays EXACT)."""
    by_question = {}
    for qtext, answer in ANSWERS.items():
        pairs = [(str(item["doc_name"]), int(item["page"])) for item in answer.sources]
        by_question[qtext] = chunks(pairs)
    return ReplayRetriever(by_question)


def sleeper_recorder():
    """The fake `asyncio.sleep`: records the backoffs, returns instantly."""
    slept: list[float] = []

    async def sleeper(seconds: float) -> None:
        slept.append(seconds)

    return slept, sleeper


def httpx_response(status: int, body: Any = None) -> httpx.Response:
    """A local httpx.Response standing in for the judge endpoint's reply."""
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    if body is None:
        return httpx.Response(status, request=request)
    return httpx.Response(status, request=request, json=body)


def _wrapped(inner: Exception) -> Exception:
    outer = InstructorRetryException(
        "failed after 4 attempts", n_attempts=4, total_usage=None
    )
    outer.__cause__ = inner  # the wrap instructor's handler performs at re-raise
    return outer


def _run(coro):
    import asyncio

    return asyncio.run(coro)


# --- the bridge: openai-SDK exception → shared TransportError -------------------


def test_bridge_maps_daily_quota_429_keeping_the_per_day_detail():
    error = judging._bridge_transport_error(
        openai.RateLimitError(
            "rate limited",
            response=httpx_response(429, {"error": {"usage": {"per-day": "limit"}}}),
            body={"error": {"usage": {"per-day": "limit"}}},
        )
    )
    assert error.status == 429
    assert "per-day" in error.detail  # the classifier's daily-quota read survives


def test_bridge_maps_timeout_to_408_and_connection_failure_to_502():
    assert judging._bridge_transport_error(
        openai.APITimeoutError(request=httpx.Request("POST", "https://x"))
    ).status == 408
    connection = judging._bridge_transport_error(
        openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    )
    assert connection.status == 502


def test_bridge_keeps_the_status_and_the_body_json_in_the_detail():
    error = judging._bridge_transport_error(
        openai.InternalServerError(
            "upstream exploded",
            response=httpx_response(503, {"error": "maintenance"}),
            body={"error": "maintenance"},
        )
    )
    assert error.status == 503
    assert "upstream exploded" in error.detail
    assert "maintenance" in error.detail  # body JSON travels with the detail


def test_bridge_retries_a_burst_429_with_shared_backoff_and_counts_every_attempt():
    slept, sleeper = sleeper_recorder()
    seen_kwargs: list[dict[str, Any]] = []

    async def real_create(**kwargs):
        seen_kwargs.append(kwargs)
        if len(seen_kwargs) < 3:
            raise openai.RateLimitError(
                "rate limited", response=httpx_response(429), body=None
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=None)])

    completions = judging._JudgeCompletions(
        real_create, retries=2, sleeper=sleeper, counters={"judge_calls": 0, "judge_retries": 0}
    )

    async def call():
        return await completions.create(
            model="judge-model", messages=[{"role": "user", "content": "q"}]
        )

    body = _run(call())
    assert body.choices  # the 3rd attempt succeeded
    assert slept == [2.0, 4.0]  # the shared exponential backoff (2s, 4s…)
    assert completions._counters == {"judge_calls": 3, "judge_retries": 2}
    assert seen_kwargs == [
        {"model": "judge-model", "messages": [{"role": "user", "content": "q"}]}
    ] * 3  # every attempt forwards the SAME completion request


def test_bridge_raises_the_daily_quota_429_immediately_without_a_sleep():
    slept, sleeper = sleeper_recorder()

    async def real_create(**kwargs):
        raise openai.RateLimitError(
            "quota exceeded",
            response=httpx_response(429, {"error": {"usage": {"per-day": "limit"}}}),
            body={"error": {"usage": {"per-day": "limit"}}},
        )

    completions = judging._JudgeCompletions(
        real_create, retries=3, sleeper=sleeper, counters={"judge_calls": 0, "judge_retries": 0}
    )
    with pytest.raises(TransportError) as raised:
        _run(completions.create(model="m", messages=[{"role": "user", "content": "q"}]))
    assert raised.value.status == 429 and "per-day" in raised.value.detail
    assert slept == []  # no time bought back-off a daily quota
    assert completions._counters == {"judge_calls": 1, "judge_retries": 0}


def test_bridge_exhausts_the_transient_budget_then_raises():
    slept, sleeper = sleeper_recorder()

    async def real_create(**kwargs):
        raise openai.InternalServerError(
            "upstream", response=httpx_response(500), body=None
        )

    completions = judging._JudgeCompletions(
        real_create, retries=2, sleeper=sleeper, counters={"judge_calls": 0, "judge_retries": 0}
    )
    with pytest.raises(TransportError) as raised:
        _run(completions.create(model="m", messages=[{"role": "user", "content": "q"}]))
    assert raised.value.status == 500
    assert slept == [2.0, 4.0]  # all in-budget backoffs paid
    assert completions._counters == {"judge_calls": 3, "judge_retries": 2}


def test_bridge_treats_an_http_200_without_choices_as_a_502_and_retries():
    slept, sleeper = sleeper_recorder()
    responses = iter([SimpleNamespace(choices=None), SimpleNamespace(choices=["ok"])])

    async def real_create(**kwargs):
        return next(responses)

    completions = judging._JudgeCompletions(
        real_create, retries=1, sleeper=sleeper, counters={"judge_calls": 0, "judge_retries": 0}
    )
    body = _run(completions.create(model="m", messages=[{"role": "user", "content": "q"}]))
    assert body.choices == ["ok"]
    assert slept == [2.0]  # the unusable body bought one backoff, not a new taxonomy
    assert completions._counters == {"judge_calls": 2, "judge_retries": 1}


def test_bridge_never_retries_a_client_error():
    slept, sleeper = sleeper_recorder()

    async def real_create(**kwargs):
        raise openai.BadRequestError(
            "bad request", response=httpx_response(400, {"error": "bad"}), body=None
        )

    completions = judging._JudgeCompletions(
        real_create, retries=3, sleeper=sleeper, counters={"judge_calls": 0, "judge_retries": 0}
    )
    with pytest.raises(TransportError) as raised:
        _run(completions.create(model="m", messages=[{"role": "user", "content": "q"}]))
    assert raised.value.status == 400
    assert slept == [] and completions._counters == {"judge_calls": 1, "judge_retries": 0}


def test_bridge_treats_an_http_200_with_empty_content_as_a_502_and_retries():
    """An EMPTY assistant body poisons the next parse re-ask (OpenRouter 400s
    the non-empty-content rule on the injected thread) — so the bridge refuses
    it at the source: 502-class, one backoff, then a fresh identical attempt."""
    slept, sleeper = sleeper_recorder()
    responses = iter(
        [
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=None))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))]
            ),
        ]
    )

    async def real_create(**kwargs):
        return next(responses)

    completions = judging._JudgeCompletions(
        real_create, retries=1, sleeper=sleeper, counters={"judge_calls": 0, "judge_retries": 0}
    )
    body = _run(completions.create(model="m", messages=[{"role": "user", "content": "q"}]))
    assert body.choices[0].message.content == "ok"  # the EMPTY body never left the bridge
    assert slept == [2.0]  # the empty body bought one backoff, same 502 class
    assert completions._counters == {"judge_calls": 2, "judge_retries": 1}


def test_bridge_empty_content_never_flags_an_uninspectable_message():
    """The `message=None` body (nothing to inspect) is NOT the empty-content
    shape — the stock fakes' success shorthand must keep passing."""
    assert judging._response_is_empty(
        SimpleNamespace(choices=[SimpleNamespace(message=None)])
    ) is False
    assert judging._response_is_empty(SimpleNamespace(choices=None)) is False


# --- the judge client: a real AsyncOpenAI whose chat route is bridged -----------


def test_judge_client_is_a_real_async_openai_with_sdk_retries_off():
    client = judging.JudgeClient("https://openrouter.ai/api/v1", "judge-model", api_key="test-key")
    assert isinstance(client, AsyncOpenAI)  # instructor.from_openai insists on this
    assert client.max_retries == 0  # the bridge owns ALL transport retries (single policy)
    assert type(client.chat) is judging._JudgeChat
    assert client.chat is client.chat  # the namespace binds once and stays
    assert type(client.chat.completions) is judging._JudgeCompletions


def test_judge_client_normalizes_bare_base_urls_under_v1():
    bare = judging.JudgeClient("https://host.api", "m", api_key="k")
    direct = judging.JudgeClient("https://host.api/v1/", "m", api_key="k")
    assert str(bare.base_url).rstrip("/") == "https://host.api/v1"  # /v1 appended
    assert str(direct.base_url).rstrip("/") == "https://host.api/v1"  # already /v1: no doubling


def test_judge_client_counts_land_on_the_round_trip():
    """The counters the bridge touches are the engine's `calls`/`retries` window."""
    client = judging.JudgeClient("https://x", "m", api_key="k", retries=1)
    assert client.counters == {"judge_calls": 0, "judge_retries": 0}


# --- the stop verdicts ----------------------------------------------------------


def test_stop_reason_unwraps_the_instructor_wrapper_to_the_daily_quota():
    inner = TransportError(429, "rate limited; {per-day: limit}")
    reason, detail = judging._stop_reason(_wrapped(inner))
    assert reason == "daily-quota-429"
    assert "per-day" in detail


def test_stop_reason_classifies_a_non_daily_transport_as_loud():
    reason, _ = judging._stop_reason(_wrapped(TransportError(500, "upstream 500")))
    assert reason == "transport-error"


def test_stop_reason_context_chain_also_unwraps():
    inner = TransportError(429, "per-day")
    wrapped = RuntimeError("wrapped through except")
    wrapped.__cause__ = inner
    another = InstructorRetryException("y", n_attempts=2, total_usage=None)
    another.__context__ = wrapped  # a re-raise inside an except block chains here
    reason, _ = judging._stop_reason(another)
    assert reason == "daily-quota-429"


def test_stop_reason_without_a_transport_cause_is_a_judge_error():
    reason, detail = judging._stop_reason(ValueError("model returned nothing useful"))
    assert reason == "judge-error"
    assert "ValueError" in detail


def test_stop_reason_routes_judge_shaped_transport_failures_to_judge_error():
    """The judge's OWN structural brokenness (empty-content body, and the
    poisoned thread OpenRouter 400s over) is a judge-error, not transport —
    a fresh identical request cannot fix either shape."""
    reason, detail = judging._stop_reason(
        _wrapped(
            TransportError(
                400,
                "Provider returned error: invalid message provided at index 1: "
                "must have non-empty content or tool calls.",
            )
        )
    )
    assert reason == "judge-error" and "must have non-empty content" in detail
    reason, detail = judging._stop_reason(
        _wrapped(TransportError(502, "judge returned EMPTY content: {choices: ..."))
    )
    assert reason == "judge-error" and "EMPTY content" in detail


def test_stop_reason_keeps_a_vanilla_client_error_loud():
    reason, _ = judging._stop_reason(_wrapped(TransportError(400, "schema violation")))
    assert reason == "transport-error"  # only the judge-poisoning shape reroutes


# --- the replay classes ---------------------------------------------------------


def test_stored_pairs_parse_the_fingerprint_column_in_rank_order():
    row = {"retrieved_pages": "DOC_A:58;DOC_A:57;DOC-B:2"}
    assert judging.stored_pairs(row) == [("DOC_A", 58), ("DOC_A", 57), ("DOC-B", 2)]
    assert judging.stored_pairs({}) == []


def test_replay_class_exact_set_and_drift():
    row = {"retrieved_pages": "DOC_A:58;DOC_A:57"}
    exact = chunks([("DOC_A", 58), ("DOC_A", 57)])
    assert judging.replay_class(exact, row) == "exact"
    assert judging.replay_class(chunks([("DOC_A", 57), ("DOC_A", 58)]), row) == "set"
    assert judging.replay_class(chunks([("DOC_A", 58), ("DOC_A", 91)]), row) == "drift"


# --- the judge sidecar contract -------------------------------------------------


def test_judge_sidecar_columns_are_the_exact_contract():
    assert judging.JUDGE_COLUMNS == (
        "financebench_id",
        "mode",
        "config",
        "question",
        "type",
        "faithfulness",
        "answer_precision",
        "answer_recall",
        "context_replay",
    )
    # One owner per shape: judging imports the vocabulary from eval_summary
    # (identity, not a twin), answer-first in the summary surfaces' order.
    assert judging.JUDGED_METRICS == ("answer_precision", "answer_recall", "faithfulness")
    assert judging.JUDGED_METRICS is eval_summary.JUDGED_METRICS


def test_verdict_vocabulary_has_no_restated_twin():
    """A module that carries the verdict tuple imports the eval_summary object
    (identity, not a twin), so the prompt, judge file, report, and renderers
    cannot drift (CODING_STANDARDS.md, "One owner per shape")."""
    for module in (judging, eval_module, reporting):
        assert getattr(module, "VERDICTS", eval_summary.VERDICTS) is eval_summary.VERDICTS


def test_judge_artifact_paths_are_renamed_from_the_ragas_era():
    results_dir = Path("results") / "eval"
    assert (
        judging.judge_csv_path(results_dir, "cfg", "dense")
        == results_dir / "cfg_dense_judge.csv"
    )
    assert (
        judging.judge_manifest_path(results_dir, "cfg", "dense")
        == results_dir / "cfg_dense_judge_manifest.json"
    )


def empty_row(fid: str) -> dict[str, str]:
    return {
        "financebench_id": fid,
        "mode": "dense",
        "config": "testcfg",
        "question": "q",
        "type": "t",
        "faithfulness": judging.NA,
        "answer_precision": judging.NA,
        "answer_recall": judging.NA,
        "context_replay": "exact",
    }


def test_append_judge_row_writes_the_header_once_and_validates_the_columns(tmp_path):
    path = tmp_path / "testcfg_dense_judge.csv"
    judging.append_judge_row(path, {**empty_row("fid_001"), "faithfulness": "0.8000"})
    judging.append_judge_row(path, empty_row("fid_002"))
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002"]  # header NOT repeated
    assert list(rows[0]) == list(judging.JUDGE_COLUMNS)  # the exact contract, ordered
    with pytest.raises(ValueError):
        judging.append_judge_row(path, {**empty_row("fid_003"), "extra": "no"})


def test_judged_keys_collect_the_resume_set(tmp_path):
    path = tmp_path / "testcfg_dense_judge.csv"
    judging.append_judge_row(path, empty_row("fid_001"))
    judging.append_judge_row(path, empty_row("fid_002"))
    assert judging.judged_keys(path) == {("fid_001", "dense"), ("fid_002", "dense")}
    assert judging.judged_keys(tmp_path / "missing.csv") == set()


def test_format_metric_trims_to_4dp_or_reports_na():
    assert judging._format_metric(0.5) == "0.5000"
    assert judging._format_metric(0.8) == "0.8000"
    assert judging._format_metric(float("nan")) == judging.NA
    assert judging._format_metric(None) == judging.NA
    assert judging._format_metric("not a number") == judging.NA


# --- the judged summary block ---------------------------------------------------


def test_judge_means_cover_every_finite_verdict_including_drift_rows():
    """All three judged metrics are rank-free: every finite 0..1 verdict counts.
    A drift row's answer precision/recall are real judged values (judged from
    the stored texts); its faithfulness cell is n-a and counted out."""
    rows = [
        {**empty_row("a"), "type": "domain-relevant", "faithfulness": "0.8000",
         "answer_precision": "0.4000", "answer_recall": "1.0000", "context_replay": "exact"},
        {**empty_row("b"), "type": "metrics-generated", "faithfulness": "0.2000",
         "answer_precision": "0.0000", "answer_recall": "0.5000", "context_replay": "set"},
        {**empty_row("c"), "type": "novel-generated", "faithfulness": judging.NA,
         "answer_precision": "0.2500", "answer_recall": "0.5000", "context_replay": "drift"},
    ]
    means = judging._judge_means(rows)
    assert means["answer_precision"]["mean"] == pytest.approx((0.4 + 0.0 + 0.25) / 3)
    assert means["answer_precision"]["ranked"] == 3 and means["answer_precision"]["na"] == 0
    assert means["answer_recall"]["mean"] == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert means["faithfulness"]["mean"] == pytest.approx((0.8 + 0.2) / 2)  # exact + set count
    assert means["faithfulness"]["ranked"] == 2 and means["faithfulness"]["na"] == 1
    assert means["context_replay"] == {"exact": 1, "set": 1, "drift": 1}


def test_summarize_judge_groups_by_question_type_with_an_overall_block():
    rows = [
        {**empty_row("a"), "type": "domain-relevant",
         "faithfulness": "0.8000", "answer_precision": "0.4000",
         "answer_recall": "1.0000", "context_replay": "exact"},
        {**empty_row("b"), "type": "novel-generated",
         "faithfulness": judging.NA, "answer_precision": "0.2500",
         "answer_recall": "0.5000", "context_replay": "drift"},
    ]
    summary = judging.summarize_judge(rows)
    assert summary["rows"] == 2
    assert set(summary["by_question_type"]) == {"domain-relevant", "novel-generated"}
    by_type = summary["by_question_type"]
    assert by_type["domain-relevant"]["faithfulness"]["mean"] == pytest.approx(0.8)
    assert summary["overall"]["answer_recall"]["ranked"] == 2  # the drift row counts here
    assert summary["overall"]["faithfulness"]["ranked"] == 1
    assert summary["overall"]["faithfulness"]["na"] == 1


def test_merge_with_summary_keeps_the_base_block_untouched_and_drops_the_ragas_key():
    merged = judging.merge_with_summary({"overall": {"questions": 3}}, {"rows": 3})
    assert merged["judge"] == {"rows": 3}  # the judged block under the judge name
    assert merged["overall"] == {"questions": 3}  # the base block untouched
    assert "ragas" not in merged  # the --ragas-era key is gone


# --- the judged engine construction ---------------------------------------------


def test_judge_from_config_binds_its_own_block_with_a_pinned_temperature():
    engine = judging.judge_from_config(judge_config())
    assert engine.model == JUDGE_BLOCK["model"] == engine.llm.model  # the judge's OWN model
    from ragas.llms.base import InstructorBaseRagasLLM

    assert isinstance(engine.llm, InstructorBaseRagasLLM)  # the modern path, not the wrapper
    assert engine.llm.model_args["temperature"] == 0.0  # PINNED regardless of the block
    assert engine.llm.model_args["max_tokens"] == 4096  # ragas's 1024 default truncates JSON
    assert engine.client.retries == 2  # the block's own retry budget (ADR-0002)
    assert engine.client.timeout == 5.0  # the block's own per-request timeout


def test_judge_metrics_are_faithfulness_plus_two_factual_correctness_modes():
    engine = judging.judge_from_config(judge_config())
    from ragas.metrics.collections import FactualCorrectness, Faithfulness

    assert type(engine.metrics["faithfulness"]) is Faithfulness
    assert type(engine.metrics["answer_precision"]) is FactualCorrectness
    assert type(engine.metrics["answer_recall"]) is FactualCorrectness
    assert engine.metrics["answer_precision"].mode == "precision"
    assert engine.metrics["answer_recall"].mode == "recall"


def test_factual_correctness_rides_the_library_granularity_when_the_block_is_silent():
    """No atomicity/coverage keys on the block: the knobs stay unpassed (never
    default-raised) and the instances keep the library's own defaults."""
    assert judging._factual_kwargs(dict(JUDGE_BLOCK)) == {}
    assert judging._factual_kwargs({**JUDGE_BLOCK, "retries": 9}) == {}  # only the knobs plumb
    engine = judging.judge_from_config(judge_config())
    for name in ("answer_precision", "answer_recall"):
        assert engine.metrics[name].atomicity == "low"  # the library default
        assert engine.metrics[name].coverage == "low"


def test_factual_correctness_carries_the_judge_block_knobs_when_set():
    block = {**JUDGE_BLOCK, "atomicity": "high", "coverage": "high"}
    engine = judging.judge_from_config(make_config(eval={"judge_llm": block}))
    for name in ("answer_precision", "answer_recall"):
        assert engine.metrics[name].atomicity == "high"
        assert engine.metrics[name].coverage == "high"


def test_factual_knobs_reject_values_outside_the_library_vocabulary():
    with pytest.raises(ValueError) as raised:
        judging.judge_from_config(
            make_config(eval={"judge_llm": {**JUDGE_BLOCK, "atomicity": "nonsense"}})
        )
    assert "atomicity" in str(raised.value)


def test_judge_from_config_uses_the_blocks_own_generation_cap():
    block = {**JUDGE_BLOCK, "max_tokens": 2048}
    engine = judging.judge_from_config(make_config(eval={"judge_llm": block}))
    assert engine.llm.model_args["max_tokens"] == 2048  # the block wins over the default


def test_judge_from_config_threading_a_sleeper_recorder():
    slept, sleeper = sleeper_recorder()
    engine = judging.judge_from_config(judge_config(), sleeper=sleeper)
    assert engine.client._sleeper is sleeper  # the backoff buys recorded, real time free


def test_judge_from_config_rejects_a_missing_or_keyless_block():
    with pytest.raises(ValueError) as missing_block:
        judging.judge_from_config(make_config())
    assert "eval.judge_llm is not usable" in str(missing_block.value)
    keyless = {k: v for k, v in JUDGE_BLOCK.items() if k != "api_key"}
    config = make_config(eval={"judge_llm": keyless})
    with pytest.raises(ValueError) as missing_key:
        judging.judge_from_config(config)
    assert "resolves no API key" in str(missing_key.value)


def test_judged_import_sets_telemetry_off_before_any_ragas_import():
    """Cold-interpreter check: the offline-silence env flag is set during the
    module's import, BEFORE ragas' first use reads it — judged calls stay dark."""
    import subprocess
    import sys

    cold = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; os.environ.pop('RAGAS_DO_NOT_TRACK', None);"
            "import rag_core.judging; print(os.environ['RAGAS_DO_NOT_TRACK'])",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert cold.returncode == 0
    assert cold.stdout.strip() == "true"


def test_judge_from_config_serving_llm_stays_uncoupled():
    engine = judging.judge_from_config(judge_config())
    assert engine.model.startswith("minimax/")  # NOT make_config's serving model
    assert "serving-model" not in engine.model


# --- the pass runner through the run_eval seam -----------------------------------


def run_full(tmp_path, *, judge, retriever=None, answers=None, mark_baseline=False):
    """run_eval with a canned base pass; the judged pass rides the built-in `both` default."""
    return eval_module.run_eval(
        judge_config(),
        modes=("dense",),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=tmp_path / "results" / "eval",
        answer=ScriptedAnswer(answers if answers is not None else ANSWERS),
        retriever=retriever if retriever is not None else base_retriever(),
        judge_factory=lambda config: judge,
        mark_baseline=mark_baseline,
    )


def judge_sidecar(tmp_path) -> list[dict[str, str]]:
    path = tmp_path / "results" / "eval" / "testcfg_dense_judge.csv"
    return list(csv.DictReader(path.open(encoding="utf-8")))


def test_run_judge_judges_completed_rows_into_the_judge_sidecar(tmp_path):
    judge = FakeJudge()
    outcome = run_full(tmp_path, judge=judge)

    results = tmp_path / "results" / "eval"
    assert not (results / "testcfg_dense_ragas.csv").exists()  # the ragas sidecar is gone
    rows = judge_sidecar(tmp_path)
    assert list(rows[0]) == list(judging.JUDGE_COLUMNS)  # EXACT contract, ordered
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
    assert all(r["mode"] == "dense" and r["config"] == "testcfg" for r in rows)
    assert all(r["context_replay"] == "exact" for r in rows)  # fingerprint replay
    assert rows[0]["question"] == "Q fid_001?" and rows[0]["type"] == "domain-relevant"
    assert rows[0]["faithfulness"] == "0.8000"
    assert rows[0]["answer_precision"] == "0.4000"
    assert rows[0]["answer_recall"] == "1.0000"

    # the judged row carries the ledger's stored answer vs the gold answer directly
    first = judge.scored[0]
    assert first["response"] == "The ratio is 0.69 [1]."
    assert "0.69" in first["reference"]
    assert len(first["retrieved_contexts"]) == 2  # faithfulness rides replayed contexts
    assert first["retrieved_contexts"][0] == "context DOC_A page 58"

    # the pass record: judge model from its OWN block, exact hosted-call counts
    record = outcome["runs"][0]["judge"]
    assert record["rows_judged"] == 3 and record["rows_already_judged"] == 0
    assert record["stop"] == {"reason": "completed", "detail": ""}
    assert record["judge_model"] == "fake-judge"
    assert record["judge_calls"] == 3  # the fake reports one call per judged row
    assert record["judge_retries"] == 0

    summary = json.loads((results / "testcfg_dense_summary.json").read_text(encoding="utf-8"))
    assert summary["judge"]["rows"] == 3
    assert summary["judge"]["overall"]["faithfulness"]["mean"] == pytest.approx(0.8)
    assert summary["judge"]["overall"]["answer_recall"]["ranked"] == 3
    assert "overall" in summary and "questions" in summary["overall"]  # base block intact
    text = (results / "testcfg_dense_summary.json").read_text(encoding="utf-8")
    assert "context_recall" not in text and "context_precision" not in text
    assert "ragas" not in text  # the --ragas-era metric set is gone from new artifacts

    manifest = json.loads(
        (results / "testcfg_dense_judge_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["resume_key"] == "(financebench_id, mode)"
    assert manifest["judge_model"] == "fake-judge"
    assert manifest["metrics"] == list(judging.JUDGED_METRICS)
    run_record = manifest["runs"][0]
    assert run_record["stop"]["reason"] == "completed"
    assert run_record["rows_judged"] == 3
    assert run_record["judge_calls"] == 3 and run_record["judge_retries"] == 0


def test_run_judge_rewrites_the_summary_csv_with_the_judged_means(tmp_path):
    """The judged pass rewrites BOTH summary surfaces from ONE summary dict:
    the summary CSV gains the judged means with their `*_ranked` coverage
    counts rendered beside them — the same judged state the JSON block holds —
    and every pass record carries the summary CSV path (ticket 05's marker)."""
    outcome = run_full(tmp_path, judge=FakeJudge())

    results = tmp_path / "results" / "eval"
    path = results / "testcfg_dense_summary.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [row["question_type"] for row in rows] == [
        "domain-relevant",
        "metrics-generated",
        "novel-generated",
        "overall",
    ]
    overall = rows[-1]
    assert overall["n"] == "3"
    assert overall["answer_precision"] == "0.4000"  # the judged means run over finite cells
    assert overall["answer_precision_ranked"] == "3"
    assert overall["answer_recall"] == "1.0000" and overall["answer_recall_ranked"] == "3"
    assert overall["faithfulness"] == "0.8000" and overall["faithfulness_ranked"] == "3"
    per_type = rows[0]
    assert per_type["faithfulness"] == "0.8000" and per_type["faithfulness_ranked"] == "1"

    # both surfaces come from the SAME summary dict: the JSON's judged block
    # and the CSV's judged columns agree
    summary = json.loads((results / "testcfg_dense_summary.json").read_text(encoding="utf-8"))
    assert summary["judge"]["overall"]["answer_precision"]["mean"] == pytest.approx(0.4)
    assert summary["overall"]["numeric_na"] == 1  # numeric_na preserved in the JSON block
    assert "ragas" not in summary  # no ragas block rides the summary

    # the path rides BOTH pass records (deterministic + judged) and the judged manifest
    assert outcome["runs"][0]["summary_csv"] == str(path)
    assert outcome["runs"][0]["judge"]["summary_csv"] == str(path)
    judged_manifest = json.loads(
        (results / "testcfg_dense_judge_manifest.json").read_text(encoding="utf-8")
    )
    judged_manifest_run = judged_manifest["runs"][0]
    assert judged_manifest_run["summary_csv"] == str(path)
    assert judged_manifest_run["csv"] == str(results / "testcfg_dense_judge.csv")


def test_judged_console_prints_one_table_and_no_judged_block(tmp_path, capsys):
    """Ticket 04's console contract: the judged pass's console lines are the ONE
    summary table refreshed with judged columns — the separate judged console
    block (`== judge — rows judged so far ...` + its per-type lines) is dead,
    while the judged STOP/resume phrasing stays where it moves with the table."""
    run_full(tmp_path, judge=FakeJudge())
    console = capsys.readouterr().out

    assert "== judge — rows judged so far" not in console  # the second block is gone
    assert (
        console.count("== eval summary — config=testcfg | mode=dense") == 2
    )  # answer pass + judged refresh
    # the refreshed table carries the judged numbers (a staged window's reading
    # needs no CSV open) — judged percents print where the fake verdicts live
    assert "prec_r" in console and "faith_r" in console  # the CSV-matching column set
    assert "40.0%" in console and "80.0%" in console  # judged means are visible
    assert "100.0%" in console  # recall column filled too
    # the deterministic table before the judged pass marked the judged columns
    assert console.count("prec") >= 3  # header + judged rows over both prints


def test_mark_baseline_records_the_judged_suite_in_the_marker(tmp_path):
    """--mark-baseline after a JUDGED round (ticket 05): baseline.json points at
    the WHOLE new artifact family — the append-only ledger, the judge sidecar,
    the derived report, BOTH summary surfaces, and the manifest — forward-slashed
    so the marker travels across OSes, and snapshots the metrics under the new
    suite's names: the deterministic overall block verbatim plus the three
    judged metrics each as the summary's judged overall block records them
    (mean + ranked/na coverage). No retired metric name rides the marker."""
    run_full(tmp_path, judge=FakeJudge(), mark_baseline=True)

    results = tmp_path / "results" / "eval"
    baseline = json.loads((results / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["baseline"] is True
    assert baseline["config"] == "testcfg" and baseline["mode"] == "dense"
    assert baseline["top_k"] == 3
    assert baseline["models"] == {"llm": "fake-chat", "embeddings": "fake-embed"}
    assert baseline["question_ids"] == ["fid_001", "fid_002", "fid_003"]

    family = {
        "csv": "testcfg_dense.csv",
        "judge_csv": "testcfg_dense_judge.csv",
        "report": "testcfg_dense_report.csv",
        "summary": "testcfg_dense_summary.json",
        "summary_csv": "testcfg_dense_summary.csv",
        "manifest": "testcfg_dense_manifest.json",
    }
    for key, name in family.items():
        assert baseline[key] == str(results / name).replace("\\", "/")
        assert "\\" not in baseline[key]  # the marker travels across OSes
        assert Path(baseline[key]).is_file()  # every pointed artifact exists

    metrics = baseline["metrics"]
    summary = json.loads((results / "testcfg_dense_summary.json").read_text(encoding="utf-8"))
    for name, value in summary["overall"].items():
        assert metrics[name] == value  # the deterministic block rides verbatim
    assert metrics["faithfulness"] == {"mean": pytest.approx(0.8), "ranked": 3, "na": 0}
    assert metrics["answer_precision"] == {"mean": pytest.approx(0.4), "ranked": 3, "na": 0}
    assert metrics["answer_recall"] == {"mean": pytest.approx(1.0), "ranked": 3, "na": 0}
    marker_text = (results / "baseline.json").read_text(encoding="utf-8")
    assert "context_recall" not in marker_text  # the retired judged retrieval suite is gone
    assert "context_precision" not in marker_text
    assert "ragas" not in marker_text


def test_run_judge_replays_topk_from_the_row_not_the_config(tmp_path):
    """The retrieval replay asks for the LEDGER row's own k, not the config's."""
    judge = FakeJudge()
    retriever = base_retriever()
    run_full(tmp_path, judge=judge, retriever=retriever)
    tops = {call["question"]: call["top_k"] for call in retriever.calls}
    assert tops["Q fid_001?"] == 2  # the row's fingerprint length, not top_k=3
    assert tops["Q fid_002?"] == 2
    assert tops["Q fid_003?"] == 1


def test_run_judge_resumes_skipping_already_judged_rows(tmp_path):
    run_full(tmp_path, judge=FakeJudge())  # first pass: judges all three
    fresh = FakeJudge()
    outcome = run_full(tmp_path, judge=fresh)  # rerun: replay-verified, all skipped

    record = outcome["runs"][0]["judge"]
    assert record["rows_already_judged"] == 3
    assert record["rows_judged"] == 0
    assert record["stop"]["reason"] == "completed"
    assert fresh.calls == 0  # the new engine was never even needed
    rows = judge_sidecar(tmp_path)
    assert len(rows) == 3  # append-only: no duplicate judged rows written
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]


def test_run_judge_drift_row_scores_the_answer_metrics_and_never_faithfulness(tmp_path):
    """A drifted replay invalidates only the CONTEXT text: the stored answer vs
    the gold answer needs no contexts, so both factual metrics are still judged
    and only faithfulness reads n-a."""
    retriever = base_retriever()
    retriever.chunks["Q fid_002?"] = chunks(
        [("DOC_B", 13), ("DOC_OTHER", 99)]  # the ledger's DOC_OTHER:1 moved → neither order nor set
    )
    judge = FakeJudge()
    outcome = run_full(tmp_path, judge=judge, retriever=retriever)

    rows = judge_sidecar(tmp_path)
    drift = [row for row in rows if row["financebench_id"] == "fid_002"][0]
    assert drift["context_replay"] == "drift"  # the stale replay is on record
    assert drift["faithfulness"] == judging.NA  # stale text never judged
    assert drift["answer_precision"] == "0.4000"  # judged from the stored answer vs gold
    assert drift["answer_recall"] == "1.0000"
    scored = {entry["user_input"]: entry for entry in judge.scored}
    assert scored["Q fid_002?"]["retrieved_contexts"] is None  # no context reached the judge

    record = outcome["runs"][0]["judge"]
    assert record["rows_judged"] == 3 and record["rows_drift"] == 1  # judged WITH faith gated

    summary = json.loads(
        (tmp_path / "results" / "eval" / "testcfg_dense_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["judge"]["overall"]["answer_precision"]["ranked"] == 3  # drift counted here
    assert summary["judge"]["overall"]["faithfulness"]["ranked"] == 2  # exact rows only
    assert summary["judge"]["overall"]["faithfulness"]["na"] == 1
    assert summary["judge"]["overall"]["context_replay"]["drift"] == 1

    # the summary CSV renders the SAME judged state from the same dict: the
    # drift-gated faithfulness is absent-but-counted (never a fake value)
    csv_rows = list(
        csv.DictReader(
            (tmp_path / "results" / "eval" / "testcfg_dense_summary.csv").open(
                encoding="utf-8"
            )
        )
    )
    by_type = {row["question_type"]: row for row in csv_rows}
    drift_type = by_type["metrics-generated"]
    assert drift_type["faithfulness"] == "n-a" and drift_type["faithfulness_ranked"] == "0"
    assert drift_type["answer_precision"] == "0.4000"  # judged from the stored texts
    assert drift_type["answer_precision_ranked"] == "1"
    overall = csv_rows[-1]
    assert overall["faithfulness"] == "0.8000" and overall["faithfulness_ranked"] == "2"
    assert overall["answer_precision_ranked"] == "3"  # the drift row's finite cell

    # rerun: the drift row IS a judged key — never re-replayed, never re-judged
    fresh = FakeJudge()
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense",),
        eval_set_path=tmp_path / "eval_set.json",
        results_dir=tmp_path / "results" / "eval",
        answer=ScriptedAnswer(ANSWERS),
        retriever=retriever,
        judge_factory=lambda config: fresh,
    )
    record = outcome["runs"][0]["judge"]
    assert record["rows_already_judged"] == 3
    assert record["rows_judged"] == 0
    assert fresh.calls == 0  # the replay would only drift again: never re-judged


def test_run_judge_set_replay_keeps_faithfulness_valid_over_the_joined_blob(tmp_path):
    retriever = base_retriever()
    retriever.chunks["Q fid_002?"] = chunks(
        [("DOC_OTHER", 1), ("DOC_B", 13)]  # SAME set, different order: RRF tie replay
    )
    judge = FakeJudge()
    run_full(tmp_path, judge=judge, retriever=retriever)

    rows = judge_sidecar(tmp_path)
    set_row = [row for row in rows if row["financebench_id"] == "fid_002"][0]
    assert set_row["context_replay"] == "set"
    assert set_row["faithfulness"] == "0.8000"  # the blob join is order-blind: valid
    assert set_row["answer_precision"] == "0.4000" and set_row["answer_recall"] == "1.0000"
    scored = {entry["user_input"]: entry for entry in judge.scored}
    assert scored["Q fid_002?"]["retrieved_contexts"] == [  # the SET order, replayed as-is
        "context DOC_OTHER page 1",
        "context DOC_B page 13",
    ]


def test_run_judge_insufficiency_row_is_recorded_n_a_never_scored(tmp_path):
    """A refusal is recorded as NOT EXERCISED: every judged cell n-a, zero judge
    calls spent on it, and the row still becomes a judged key (never retried)."""
    answers = dict(ANSWERS)
    answers["Q fid_003?"] = canned_answer(
        "Q fid_003?",
        sources=[source(1, "DOC_C", 1)],
        text=prompts.INSUFFICIENCY_STATEMENT,
        insufficient=True,
    )
    judge = FakeJudge()
    outcome = run_full(tmp_path, judge=judge, answers=answers)

    record = outcome["runs"][0]["judge"]
    assert record["stop"]["reason"] == "completed"  # the pass kept going
    assert record["rows_insufficient"] == 1
    assert record["rows_judged"] == 2  # the refusal never reached the judge
    assert len(judge.scored) == 2

    refusal = [row for row in judge_sidecar(tmp_path) if row["financebench_id"] == "fid_003"][0]
    assert refusal["faithfulness"] == judging.NA  # a refusal is "not exercised", never a zero
    assert refusal["answer_precision"] == judging.NA
    assert refusal["answer_recall"] == judging.NA
    assert refusal["context_replay"] == judging.NA  # no replay taken for a skipped row

    # the summary CSV marks the refusal group's judged columns the same way:
    # coverage counts where the judged rows exist, absence marks where none
    csv_rows = list(
        csv.DictReader(
            (tmp_path / "results" / "eval" / "testcfg_dense_summary.csv").open(encoding="utf-8")
        )
    )
    by_type = {row["question_type"]: row for row in csv_rows}
    refused = by_type["novel-generated"]
    for metric in ("answer_precision", "answer_recall", "faithfulness"):
        assert refused[metric] == "n-a" and refused[f"{metric}_ranked"] == "0"
    overall = csv_rows[-1]
    assert overall["answer_precision_ranked"] == "2"  # the refusal never fakes a value
    assert overall["faithfulness"] == "0.8000" and overall["faithfulness_ranked"] == "2"

    # rerun: the n-a row remains a judged key — no re-attempt, no judge calls
    fresh = FakeJudge()
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense",),
        eval_set_path=tmp_path / "eval_set.json",
        results_dir=tmp_path / "results" / "eval",
        answer=ScriptedAnswer(answers),
        judge_factory=lambda config: fresh,
    )
    record = outcome["runs"][0]["judge"]
    assert record["rows_already_judged"] == 3 and record["rows_judged"] == 0
    assert fresh.calls == 0


def test_run_judge_empty_text_row_is_recorded_n_a(tmp_path):
    answers = dict(ANSWERS)
    answers["Q fid_002?"] = canned_answer(
        "Q fid_002?", sources=[source(1, "DOC_B", 13)], text="   "
    )
    judge = FakeJudge()
    outcome = run_full(tmp_path, judge=judge, answers=answers)

    record = outcome["runs"][0]["judge"]
    assert record["rows_text_missing"] == 1 and record["rows_judged"] == 2
    assert len(judge.scored) == 2
    blank = [row for row in judge_sidecar(tmp_path) if row["financebench_id"] == "fid_002"][0]
    assert blank["faithfulness"] == "n-a"  # no contexts, no verdict, never a zero
    assert blank["answer_precision"] == "n-a"
    assert blank["answer_recall"] == "n-a"


def test_run_judge_daily_quota_429_stops_cleanly_keeping_rows(tmp_path, capsys):
    inner = TransportError(429, "HTTP request failed [429]: per-day limit exhausted")
    judge = FakeJudge(error=_wrapped(inner), error_on_row=2)
    outcome = run_full(tmp_path, judge=judge)

    record = outcome["runs"][0]["judge"]
    assert record["stop"]["reason"] == "daily-quota-429"
    assert record["rows_judged"] == 1  # fid_001 judged before the raise
    assert record["remaining_fids"] == ["fid_002", "fid_003"]  # resume state recorded
    console = capsys.readouterr().out
    assert "STOP: judge daily quota reached" in console  # the resume note is printed
    assert "fid_002" in console  # ...with the unfinalized rows spelled out
    rows = judge_sidecar(tmp_path)
    assert [r["financebench_id"] for r in rows] == ["fid_001"]  # completed rows kept
    manifest = json.loads(
        (tmp_path / "results" / "eval" / "testcfg_dense_judge_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["runs"][0]["stop"]["reason"] == "daily-quota-429"
    # the pass record (ticket 02): exact judge calls/retries, the remaining ids,
    # and the sidecar path live on the judged manifest
    last = manifest["runs"][-1]
    assert last["judge_calls"] == 2 and last["judge_retries"] == 0  # 1 judged + the 429 attempt
    assert last["remaining_fids"] == ["fid_002", "fid_003"]
    assert last["csv"] == str(tmp_path / "results" / "eval" / "testcfg_dense_judge.csv")


def test_run_judge_daily_quota_resume_completes_the_rest(tmp_path):
    inner = TransportError(429, "HTTP request failed [429]: per-day limit exhausted")
    run_full(tmp_path, judge=FakeJudge(error=_wrapped(inner), error_on_row=2))
    outcome = run_full(tmp_path, judge=FakeJudge())  # the resume pass

    record = outcome["runs"][0]["judge"]
    assert record["stop"]["reason"] == "completed"
    assert record["rows_already_judged"] == 1  # fid_001 skipped from the earlier pass
    assert record["rows_judged"] == 2
    rows = judge_sidecar(tmp_path)
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]


def test_run_judge_transport_error_after_budget_stops_loudly(tmp_path):
    judge = FakeJudge(
        error=_wrapped(TransportError(500, "HTTP request failed [500]: upstream exploded")),
        error_on_row=1,
    )
    outcome = run_full(tmp_path, judge=judge)
    record = outcome["runs"][0]["judge"]
    assert record["stop"]["reason"] == "transport-error"  # NOT the clean daily-quota path
    assert record["remaining_fids"] == ["fid_001", "fid_002", "fid_003"]


class PoisonOnceJudge(FakeJudge):
    """Row 1 raises the instructor wrap around our judge-shaped TransportError
    (the live cohere poisoned-thread shape: the model returned an EMPTY
    content body, the re-ask thread carried it, OpenRouter 400'd the send);
    rows after it judge normally."""

    async def score(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise _wrapped(
                TransportError(
                    400,
                    "Provider returned error: invalid message provided at index 1: "
                    "must have non-empty content or tool calls.",
                )
            )
        return await super().score(*args, **kwargs)


def test_run_judge_records_a_judge_error_row_and_continues(tmp_path):
    """A structurally broken judge response is ITS OWN row's problem: the row
    records n-a (fresh attempts cannot un-poison the thread) and the window's
    remaining rows still get judged — one bad row never ends every rerun."""
    judge = PoisonOnceJudge()
    outcome = run_full(tmp_path, judge=judge)

    record = outcome["runs"][0]["judge"]
    assert record["stop"]["reason"] == "completed"  # the pass kept going
    assert record["rows_judge_error"] == 1 and record["judge_error_ids"] == ["fid_001"]
    assert record["judge_error_detail"]  # the clipped poisoned-thread detail is kept
    assert record["rows_judged"] == 2  # fid_002 / fid_003 judged after the error
    assert len(judge.scored) == 2  # the poisoned row never reached a verdict

    rows = judge_sidecar(tmp_path)
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
    first = rows[0]
    assert first["context_replay"] == "exact"  # the replay verdict still travels
    assert first["faithfulness"] == first["answer_precision"] == first["answer_recall"] == "n-a"
    assert rows[1]["faithfulness"] == "0.8000"  # the healthy rows are real judgements
    summary = json.loads(
        (tmp_path / "results" / "eval" / "testcfg_dense_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["judge"]["rows"] == 3
    assert summary["judge"]["overall"]["faithfulness"]["mean"] == pytest.approx(0.8)  # n-a excluded


def test_run_judge_record_never_carries_key_material(tmp_path):
    outcome = run_full(tmp_path, judge=FakeJudge())
    text = json.dumps(outcome)
    assert "test-key" not in text  # the block's literal api_key never leaves the client


# --- ticket 02: the runner integrates the judged pass (default both) -------------


class ModeAnswer(ScriptedAnswer):
    """Scripted answers dispatched by the MODE kwarg, one event per call."""

    def __init__(self, by_mode, events):
        super().__init__({})
        self.by_mode = by_mode
        self.events = events

    def __call__(self, question, config, **kwargs):
        self.calls += 1
        mode = kwargs["mode"]
        self.events.append(f"answer|{mode}|{question}")
        return self.by_mode[mode][question]


class EventJudge(FakeJudge):
    """FakeJudge recording one event per scored row, labeled per judged pass."""

    def __init__(self, label, events):
        super().__init__()
        self.label = label
        self.events = events

    async def score(self, *, user_input, response, reference, retrieved_contexts=None):
        self.events.append(f"judge|{self.label}|{user_input}")
        return await super().score(
            user_input=user_input,
            response=response,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )


def answers_for_mode(mode):
    """The canned ANSWERS rebuilt as Answers OF the named retrieval mode."""
    return {
        qtext: canned_answer(qtext, sources=list(a.sources), text=a.answer, mode=mode)
        for qtext, a in ANSWERS.items()
    }


def judged_pass_journal(events):
    """A judge_factory journaling each judged pass: a fresh EventJudge per call
    (one per mode), the first created engine is the first judged pass."""
    made = []

    def factory(config):
        engine = EventJudge(f"pass{len(made)}", events)
        made.append(engine)
        return engine

    return factory, made


def test_run_eval_mode_both_answers_both_then_judges_dense_pass_then_hybrid(tmp_path):
    """--mode both --judge both (the default): two answer passes (dense, then
    hybrid), then two judged passes in the same order — and each judged pass
    judges ONLY its mode's ledger rows into its own sidecar + judged manifest."""
    events = []
    factory, made = judged_pass_journal(events)
    results = tmp_path / "results" / "eval"
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense", "hybrid"),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=results,
        answer=ModeAnswer(
            {"dense": answers_for_mode("dense"), "hybrid": answers_for_mode("hybrid")},
            events,
        ),
        retriever=base_retriever(),
        judge_factory=factory,
    )

    # the answering order: dense's three rows first, then hybrid's three
    dense_answers = [e.split("|", 2)[2] for e in events if e.startswith("answer|dense|")]
    hybrid_answers = [e.split("|", 2)[2] for e in events if e.startswith("answer|hybrid|")]
    assert dense_answers == ["Q fid_001?", "Q fid_002?", "Q fid_003?"]
    assert hybrid_answers == ["Q fid_001?", "Q fid_002?", "Q fid_003?"]
    answered = [e for e in events if e.startswith("answer|")]
    judged = [e for e in events if e.startswith("judge|")]
    assert events.index(judged[0]) > events.index(answered[-1])  # all answers before judging
    # the judged order: dense's pass first (pass0), then hybrid's (pass1), ledger order within
    assert [e.split("|")[1] for e in judged] == ["pass0"] * 3 + ["pass1"] * 3
    assert [e.split("|", 2)[2] for e in judged] == [
        "Q fid_001?",
        "Q fid_002?",
        "Q fid_003?",
    ] * 2
    assert len(made) == 2  # one judge engine per judged pass

    # per-mode sidecars: mode-scoped rows of the exact judged contract
    for mode in ("dense", "hybrid"):
        rows = list(
            csv.DictReader((results / f"testcfg_{mode}_judge.csv").open(encoding="utf-8"))
        )
        assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
        assert all(r["mode"] == mode and r["config"] == "testcfg" for r in rows)
        assert all(r["context_replay"] == "exact" for r in rows)

    # the outcome carries both judged records with the exact per-pass counts
    assert [run["mode"] for run in outcome["runs"]] == ["dense", "hybrid"]
    dense_record = outcome["runs"][0]["judge"]
    hybrid_record = outcome["runs"][1]["judge"]
    assert dense_record["mode"] == "dense" and hybrid_record["mode"] == "hybrid"
    assert dense_record["judge_calls"] == 3 and hybrid_record["judge_calls"] == 3
    assert dense_record["stop"] == {"reason": "completed", "detail": ""}

    # judged manifests per mode: each pass recorded with its counts + sidecar path
    for mode in ("dense", "hybrid"):
        manifest = json.loads(
            (results / f"testcfg_{mode}_judge_manifest.json").read_text(encoding="utf-8")
        )
        last = manifest["runs"][-1]
        assert last["judge_calls"] == 3 and last["judge_retries"] == 0
        assert last["remaining_fids"] == []
        assert last["csv"] == str(results / f"testcfg_{mode}_judge.csv")

    # each mode's summary was rewritten fresh with its judged block beside the base one
    summary = json.loads((results / "testcfg_hybrid_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "hybrid"  # the base block intact
    assert summary["judge"]["rows"] == 3
    assert summary["judge"]["overall"]["answer_recall"]["ranked"] == 3


def test_run_eval_judge_dense_narrows_judging_to_only_the_dense_rows(tmp_path):
    """--judge dense among a --mode both round: hybrid is ANSWERED but never
    judged — no hybrid sidecar or judged manifest, no judged record on its
    outcome, its summary stays deterministic-only — while dense judges fully."""
    events = []
    factory, made = judged_pass_journal(events)
    results = tmp_path / "results" / "eval"
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense", "hybrid"),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=results,
        answer=ModeAnswer(
            {"dense": answers_for_mode("dense"), "hybrid": answers_for_mode("hybrid")},
            events,
        ),
        retriever=base_retriever(),
        judge="dense",
        judge_factory=factory,
    )

    judged = [e for e in events if e.startswith("judge|")]
    assert [e.split("|", 2)[2] for e in judged] == [
        "Q fid_001?",
        "Q fid_002?",
        "Q fid_003?",
    ]  # the dense rows, judged once
    rows = list(
        csv.DictReader((results / "testcfg_dense_judge.csv").open(encoding="utf-8"))
    )
    assert len(rows) == 3 and all(r["mode"] == "dense" for r in rows)
    assert not (results / "testcfg_hybrid_judge.csv").exists()
    assert not (results / "testcfg_hybrid_judge_manifest.json").exists()
    assert "judge" not in outcome["runs"][1]  # hybrid answered, never judged
    hybrid_summary = json.loads(
        (results / "testcfg_hybrid_summary.json").read_text(encoding="utf-8")
    )
    assert "judge" not in hybrid_summary
    assert len(made) == 1  # one judge engine built for the whole narrow round


def test_run_eval_judge_none_answers_both_modes_and_spends_zero_judge_calls(tmp_path):
    """--judge none: a deterministic-only round — both modes answered, ZERO judge
    calls, no judge sidecars, no judged manifests, no judged records or blocks."""
    events = []
    factory, made = judged_pass_journal(events)
    results = tmp_path / "results" / "eval"
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense", "hybrid"),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=results,
        answer=ModeAnswer(
            {"dense": answers_for_mode("dense"), "hybrid": answers_for_mode("hybrid")},
            events,
        ),
        retriever=base_retriever(),
        judge="none",
        judge_factory=factory,
    )

    assert not [e for e in events if e.startswith("judge|")]
    assert made == []  # the factory was never even consulted
    for mode in ("dense", "hybrid"):
        assert (results / f"testcfg_{mode}.csv").is_file()  # both modes answered
        assert not (results / f"testcfg_{mode}_judge.csv").exists()
        assert not (results / f"testcfg_{mode}_judge_manifest.json").exists()
        summary = json.loads(
            (results / f"testcfg_{mode}_summary.json").read_text(encoding="utf-8")
        )
        assert "judge" not in summary  # the round reports deterministic-only
    assert all("judge" not in run for run in outcome["runs"])


# --- the CLI --------------------------------------------------------------------


def test_eval_run_help_advertises_the_judge_flag():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "apps.eval", "run", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--judge" in result.stdout  # the judged rail's opt-out / narrowing flag
    assert "judge_llm" in result.stdout  # the help names the judge's OWN block


def test_eval_parser_judge_defaults_both_and_parses_the_four_choices():
    """--judge none|dense|hybrid|both (default both) replaced --ragas; using the
    retired flag is an argparse error."""
    from apps.eval.__main__ import build_parser

    parser = build_parser()
    assert parser.parse_args(["run"]).judge == "both"  # the judged rail is ON by default
    for choice in ("none", "dense", "hybrid", "both"):
        assert parser.parse_args(["run", "--judge", choice]).judge == choice
    with pytest.raises(SystemExit):  # --ragas left the CLI surface (ticket 02)
        parser.parse_args(["run", "--ragas"])


def test_eval_run_exit_code_maps_the_judged_stop_reasons(tmp_path, monkeypatch):
    from apps.eval import __main__ as eval_cli

    outcome = {
        "runs": [
            {"stop": {"reason": "completed"}, "judge": {"stop": {"reason": "daily-quota-429"}}}
        ],
    }
    monkeypatch.setattr(eval_cli.eval_module, "run_eval", lambda config, **kwargs: outcome)
    args = eval_cli.build_parser().parse_args(
        ["run", "--judge", "both", "--results-dir", str(tmp_path)]
    )
    assert eval_cli.run_run(args) == 0  # a judged daily quota IS a normal stop (rows kept)

    outcome["runs"][0]["judge"]["stop"]["reason"] = "transport-error"
    assert eval_cli.run_run(args) == 1  # a judged transport failure stays loud
    outcome["runs"][0]["judge"]["stop"]["reason"] = "judge-error"
    assert eval_cli.run_run(args) == 1
    outcome["runs"][0].pop("judge")
    assert eval_cli.run_run(args) == 0  # a completed base run (no judged pass) stays 0


# --- ticket 03: the per-question report CSV --------------------------------------


def ledger_row(fid: str, *, mode: str = "dense", numeric: str = "true") -> dict[str, str]:
    """A ledger-shaped row: the full base contract the report's details join from."""
    return {
        "financebench_id": fid,
        "mode": mode,
        "config": "testcfg",
        "question": f"Q {fid}?",
        "type": "domain-relevant",
        "gold_doc": "DOC_A",
        "gold_pages": "56",
        "gold_served_pages": "57",
        "retrieved_docs": "DOC_A",  # rides the ledger yet must NOT ride the report
        "retrieved_pages": "DOC_A:57",
        "filing_hit": "true",
        "any_gold_page_hit": "true",
        "all_gold_pages_hit": "true",
        "page_mrr": "1.0000",
        "insufficient": "false",
        "answer": "The ratio is 0.69",
        "gold_answer": "0.69 times",
        "numeric_match": numeric,
    }


def judged_cells() -> tuple[str, ...]:
    """The four sidecar-riding report cells: the three judged metrics + the replay."""
    return reporting.JUDGED_CELLS


def report_rows(tmp_path, mode: str = "dense") -> list[dict[str, str]]:
    """The report CSV rows the runner wrote for the named mode."""
    path = tmp_path / "results" / "eval" / f"testcfg_{mode}_report.csv"
    return list(csv.DictReader(path.open(encoding="utf-8")))


def test_report_columns_are_the_exact_contract_in_order():
    assert reporting.REPORT_COLUMNS == (
        "financebench_id",
        "mode",
        "config",
        "question",
        "type",
        "gold_doc",
        "gold_pages",
        "gold_served_pages",
        "retrieved_pages",
        "filing_hit",
        "any_gold_page_hit",
        "all_gold_pages_hit",
        "page_mrr",
        "insufficient",
        "answer",
        "gold_answer",
        "answer_precision",
        "answer_recall",
        "faithfulness",
        "numeric_match",
        "context_replay",
    )
    assert "retrieved_docs" not in reporting.REPORT_COLUMNS  # doc names ride in retrieved_pages


def test_report_path_names_the_per_config_mode_report(tmp_path):
    assert (
        reporting.report_path(tmp_path, "testcfg", "dense")
        == tmp_path / "testcfg_dense_report.csv"
    )


def test_join_renders_the_contract_and_drops_the_ledger_extras():
    judged = {**empty_row("fid_001"), "answer_precision": "0.4000", "answer_recall": "1.0000"}
    row = reporting.join_report_rows([ledger_row("fid_001")], [judged])[0]
    assert list(row) == list(reporting.REPORT_COLUMNS)  # the header IS the contract
    assert "retrieved_docs" not in row  # deliberately dropped from the derived surface
    assert row["retrieved_pages"] == "DOC_A:57"  # rank order; doc names ride inside the pairs
    # judged cells copy the sidecar verbatim...
    assert row["faithfulness"] == judging.NA and row["context_replay"] == "exact"
    assert row["answer_precision"] == "0.4000" and row["answer_recall"] == "1.0000"
    # ...and every detail cell is the ledger row's own, verbatim
    base = ledger_row("fid_001")
    for column in reporting.REPORT_COLUMNS:
        if column in judged_cells():
            continue
        assert row[column] == base[column]


def test_join_reads_n_a_for_rows_without_a_judgment():
    row = reporting.join_report_rows([ledger_row("fid_001")], [])[0]
    for column in judged_cells():
        assert row[column] == judging.NA
    # the ledger's verdicts and details still render — readable mid-staging
    assert row["numeric_match"] == "true"
    assert row["question"] == "Q fid_001?" and row["answer"] == "The ratio is 0.69"


def test_join_keys_on_financebench_id_and_mode():
    """A judged row of ANOTHER mode (or id) never fills a ledger row with it."""
    judged = {**empty_row("fid_001"), "mode": "hybrid", "answer_recall": "1.0000"}
    dense = reporting.join_report_rows([ledger_row("fid_001")], [judged])[0]
    assert dense["answer_recall"] == judging.NA  # the hybrid verdict stayed on its own key
    rows = reporting.join_report_rows(
        [ledger_row("fid_001"), ledger_row("fid_002")],
        [{**empty_row("fid_001"), "faithfulness": "0.9000"}],
    )
    assert rows[0]["faithfulness"] == "0.9000"
    assert rows[1]["faithfulness"] == judging.NA


def test_write_report_derives_from_the_sources_and_rewrites_in_place(tmp_path):
    results_dir = tmp_path / "results" / "eval"
    ledger = results_dir / "testcfg_dense.csv"
    sidecar = results_dir / "testcfg_dense_judge.csv"
    eval_module.append_row(ledger, ledger_row("fid_001"))
    eval_module.append_row(ledger, ledger_row("fid_002", numeric="n-a"))
    judging.append_judge_row(
        sidecar, {**empty_row("fid_001"), "answer_precision": "0.4000", "answer_recall": "1.0000"}
    )
    judging.append_judge_row(sidecar, empty_row("fid_002"))
    path = reporting.write_report(results_dir, "testcfg", "dense")
    assert path == results_dir / "testcfg_dense_report.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002"]  # ledger order
    assert rows[0]["answer_recall"] == "1.0000" and rows[0]["faithfulness"] == judging.NA
    assert rows[1]["context_replay"] == "exact" and rows[1]["answer_recall"] == judging.NA
    assert rows[1]["numeric_match"] == "n-a"  # the ledger's own verdict verbatim

    reporting.write_report(results_dir, "testcfg", "dense")  # the rerun
    assert len(list(csv.DictReader(path.open(encoding="utf-8")))) == 2  # rewritten, never appended


def test_run_eval_writes_the_report_in_contract_order_after_the_judged_pass(tmp_path):
    outcome = run_full(tmp_path, judge=FakeJudge())
    results = tmp_path / "results" / "eval"
    path = results / "testcfg_dense_report.csv"
    assert path.is_file()  # the same invocation wrote it
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == list(reporting.REPORT_COLUMNS)  # a header IS the contract
        rows = list(reader)
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
    first = rows[0]
    assert (first["faithfulness"], first["answer_precision"], first["answer_recall"]) == (
        "0.8000",
        "0.4000",
        "1.0000",
    )
    assert first["context_replay"] == "exact"
    # detail columns ride the ledger verbatim; judged cells ride the sidecar
    ledger = list(csv.DictReader((results / "testcfg_dense.csv").open(encoding="utf-8")))
    for report_row, base_row in zip(rows, ledger):
        for column in reporting.REPORT_COLUMNS:
            if column in judged_cells():
                continue
            assert report_row[column] == base_row[column]
    assert rows[2]["numeric_match"] == "n-a"  # fid_003's text-only gold verdict
    assert outcome["runs"][0]["report"] == str(path)  # the path records beside csv/summary


def test_run_eval_rerun_rewrites_the_report_and_never_touches_the_sources(tmp_path):
    run_full(tmp_path, judge=FakeJudge())
    path = tmp_path / "results" / "eval" / "testcfg_dense_report.csv"
    tampered = list(csv.DictReader(path.open(encoding="utf-8")))
    tampered[1]["faithfulness"] = "999.9"  # a stale scratch edit to the DERIVED file
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=reporting.REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(tampered)

    fresh = FakeJudge()
    outcome = run_full(tmp_path, judge=fresh)
    assert outcome["runs"][0]["rows_already_scored"] == 3  # the ledger: skipped, appended zero
    assert outcome["runs"][0]["judge"]["rows_already_judged"] == 3  # the sidecar: skipped too
    assert fresh.calls == 0  # nothing re-answered, nothing re-judged
    rows = report_rows(tmp_path)
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]  # no dupes
    assert rows[1]["faithfulness"] == "0.8000"  # rebuilt from the sources, tamper gone
    assert len(list(csv.DictReader(
        (tmp_path / "results" / "eval" / "testcfg_dense_judge.csv").open(encoding="utf-8")
    ))) == 3  # the append-only sidecar never grew


def test_run_eval_report_is_readable_mid_staging_at_a_judged_quota_stop(tmp_path):
    """A daily-quota stop keeps the judged rows it completed; the rewritten report
    fills those verdicts and reads n-a for every judgment still owed."""
    inner = TransportError(429, "HTTP request failed [429]: per-day limit exhausted")
    outcome = run_full(tmp_path, judge=FakeJudge(error=_wrapped(inner), error_on_row=2))
    rows = report_rows(tmp_path)
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
    assert rows[0]["answer_recall"] == "1.0000"  # judged before the stop: real verdicts
    for unjudged in rows[1:]:
        for column in judged_cells():
            assert unjudged[column] == judging.NA
        assert unjudged["numeric_match"]  # the deterministic details render regardless
    assert outcome["runs"][0]["report"].endswith("testcfg_dense_report.csv")


def test_run_eval_drift_row_report_shows_facts_with_na_faithfulness(tmp_path):
    """The report inherits the sidecar's replay verdict: a drift row's judged
    FACTUAL metrics render while faithfulness stays n-a (never stale text)."""
    retriever = base_retriever()
    retriever.chunks["Q fid_002?"] = chunks(
        [("DOC_B", 13), ("DOC_OTHER", 99)]  # the ledger's DOC_OTHER:1 moved → drift
    )
    run_full(tmp_path, judge=FakeJudge(), retriever=retriever)
    by_id = {r["financebench_id"]: r for r in report_rows(tmp_path)}
    assert by_id["fid_002"]["context_replay"] == "drift"
    assert by_id["fid_002"]["answer_precision"] == "0.4000"
    assert by_id["fid_002"]["answer_recall"] == "1.0000"
    assert by_id["fid_002"]["faithfulness"] == judging.NA
    assert by_id["fid_001"]["context_replay"] == "exact"  # the healthy rows ride as judged


def test_run_eval_insufficient_row_report_judged_cells_all_n_a(tmp_path):
    """A refusal is "not exercised" in the final surface too: every judged cell
    n-a, never a zero — while its ledger details (answer, insufficient) render."""
    answers = dict(ANSWERS)
    answers["Q fid_003?"] = canned_answer(
        "Q fid_003?",
        sources=[source(1, "DOC_C", 1)],
        text=prompts.INSUFFICIENCY_STATEMENT,
        insufficient=True,
    )
    run_full(tmp_path, judge=FakeJudge(), answers=answers)
    refusal = {r["financebench_id"]: r for r in report_rows(tmp_path)}["fid_003"]
    for column in judged_cells():
        assert refusal[column] == judging.NA
    assert refusal["insufficient"] == "true"
    assert refusal["numeric_match"] == "n-a"


def test_run_eval_judge_none_round_still_writes_the_report_all_na(tmp_path):
    """--judge none: the report exists after the deterministic-only round with
    every judged cell n-a — the derived surface never needs a judged sidecar."""
    factory, made = judged_pass_journal([])
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense",),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=tmp_path / "results" / "eval",
        answer=ScriptedAnswer(ANSWERS),
        retriever=base_retriever(),
        judge="none",
        judge_factory=factory,
    )
    rows = report_rows(tmp_path)
    assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
    for row in rows:
        for column in judged_cells():
            assert row[column] == judging.NA
        assert row["page_mrr"] and row["answer"] and row["retrieved_pages"]
        assert row["gold_served_pages"]  # the ledger's offset-mapped detail, joined
    assert rows[0]["gold_served_pages"] == "57"  # fid_001's own mapped page, verbatim
    assert made == []  # zero judge spend anywhere in the round
    assert outcome["runs"][0]["report"] == str(
        tmp_path / "results" / "eval" / "testcfg_dense_report.csv"
    )


def test_run_eval_mode_both_writes_one_report_per_config_and_mode(tmp_path):
    """One committed report per (config, mode): dense and hybrid each get their
    own file within the same invocation, joined from that mode's ledger + sidecar."""
    events = []
    factory, _made = judged_pass_journal(events)
    results = tmp_path / "results" / "eval"
    outcome = eval_module.run_eval(
        judge_config(),
        modes=("dense", "hybrid"),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=results,
        answer=ModeAnswer(
            {"dense": answers_for_mode("dense"), "hybrid": answers_for_mode("hybrid")},
            events,
        ),
        retriever=base_retriever(),
        judge_factory=factory,
    )
    assert [run["mode"] for run in outcome["runs"]] == ["dense", "hybrid"]
    for mode in ("dense", "hybrid"):
        rows = report_rows(tmp_path, mode=mode)
        assert [r["financebench_id"] for r in rows] == ["fid_001", "fid_002", "fid_003"]
        assert all(r["mode"] == mode and r["config"] == "testcfg" for r in rows)
        assert rows[0]["faithfulness"] == "0.8000"  # that mode's OWN judged verdicts ride
    assert outcome["runs"][1]["report"] == str(results / "testcfg_hybrid_report.csv")
