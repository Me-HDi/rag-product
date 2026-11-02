"""Regression coverage for the code-review fix: ``JudgeEngine.score`` must unwrap
ragas ``MetricResult`` verdicts into plain floats, and leave faithfulness as
NaN when the rows contexts are gated. Lives next to ``test_judging.py``."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

from rag_core.judging import JudgeClient, JudgeEngine


class _RagasStyleMetric:
    async def ascore(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(value=0.73)


def test_engine_score_unpacks_metric_result_verdicts_to_floats():
    client = JudgeClient("http://127.0.0.1", "m", api_key="x")
    engine = JudgeEngine(
        client, None,
        {"faithfulness": _RagasStyleMetric(), "answer_precision": _RagasStyleMetric(),
         "answer_recall": _RagasStyleMetric()},
    )
    verdicts = asyncio.run(
        engine.score(user_input="q", response="r", reference="g", retrieved_contexts=["ctx"])
    )
    assert verdicts["faithfulness"] == pytest.approx(0.73)
    assert verdicts["answer_precision"] == pytest.approx(0.73)
    assert verdicts["answer_recall"] == pytest.approx(0.73)
    assert all(isinstance(value, float) for value in verdicts.values())


def test_engine_score_leaves_faithfulness_nan_without_contexts():
    client = JudgeClient("http://127.0.0.1", "m", api_key="x")
    engine = JudgeEngine(
        client, None,
        {"faithfulness": _RagasStyleMetric(), "answer_precision": _RagasStyleMetric(),
         "answer_recall": _RagasStyleMetric()},
    )
    verdicts = asyncio.run(
        engine.score(user_input="q", response="r", reference="g", retrieved_contexts=None)
    )
    assert math.isnan(verdicts["faithfulness"])
    assert verdicts["answer_precision"] == pytest.approx(0.73)
    assert verdicts["answer_recall"] == pytest.approx(0.73)