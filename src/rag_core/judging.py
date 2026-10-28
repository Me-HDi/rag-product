"""Optional ragas judging layer behind `eval run --ragas` (ticket 08).

The three reference-based ragas metrics — faithfulness, context recall,
context precision (with reference) — are computed on `ragas==0.4.3`'s MODERN
collections API (`ragas.metrics.collections`, `SingleTurnSample` /
`EvaluationDataset`; the deprecated LangChain wrapper path is never touched).
The judge is a plain AsyncOpenAI-compatible construction built ONLY from the
config's `eval.judge_llm` block — its own provider/base_url/model/key-env
resolution, never coupled to `serving.llm` (spec user story 23). Temperature
is PINNED to 0 (determinism like the answering adapters), all three metrics
are LLM-only, and the `eval.embeddings` block stays intentionally unbound
this milestone.

Transport (ADR-0002, the shared `should_retry` family — no new retry
taxonomy): the judge rides a real `AsyncOpenAI` subclass whose chat route is
bridged through the ONE retry policy the repo already has. Every judge HTTP
call is translated into the repo's `TransportError` (status code plus
message/body detail — the OpenRouter daily-quota phrase `per-day` survives
inside the body JSON) and retried ONLY when the shared classifier says so:
burst 429s and transient upstream failures (408/425/500/502/503/504, plus an
HTTP-200 body without the expected `choices` → 502-class) back off
exponentially (2s, 4s, 8s… capped 30s) within the judge block's own
`retries` budget; a DAILY-quota 429 is raised immediately — the pass stops
cleanly, keeping every completed row resumable by appending ragas rows per
`(financebench_id, mode)`.

Instructor (the structured-output library ragas 0.4.3 builds on) owns its own
budget for the judge's MALFORMED structured output: its tenacity loop
(default `max_retries=3`) retries only parse/validation classes — a fresh
identical request with the error context appended — and its transport errors
are re-raised as-is, surfacing wrapped in `InstructorRetryException` with the
bridge's `TransportError` as `__cause__`. The runner unwraps that cause
instead of trusting the wrapper: two retry owners, two different bounded
budgets — parse re-asks are instructor's, transport retries are ours.

Per-row cost at the ledger's top_k=8 is eleven judge calls: 2 for
faithfulness (statement generation + NLI verdicts over the joined contexts),
1 for context recall, and 8 for context precision (ONE verdict per retrieved
context). A full 74-row pass is therefore ~800+ calls, not the ~220 an
earlier "≈3 calls/row" estimate assumed — the staged pass paces itself
through the same free-tier quota the eval ledger was charged for.

Artifact shape (the base CSV contract is untouched; ragas lives beside it):
a per-(config, mode) sidecar CSV `<config>_<mode>_ragas.csv` appended keyed
by (financebench_id, mode) — reruns skip already-judged rows and recompute
only the missing ones — plus the run summary re-merged with a `ragas` block
(per-question-type and overall means with ranked/n-a coverage counts), a
cumulative `<config>_<mode>_ragas_manifest.json` carrying each pass record,
and console lines under the eval summary.

Paper contract of a ragas row: `context_replay` records how the judged
contexts were reconstructed — the base CSV stores only retrieval FINGERPRINTS
(doc/page), never chunk bodies, so contexts are replayed with the repo's own
offline machinery (`retrieval.retriever_from_config` over the sha256 embed
cache; dense is EXACT-match to the ledger at zero hosted cost). A `set`
class (RRF equal-score ties replaying in a different order — Qdrant
tie-order nondeterminism) keeps the rank-BLIND metrics valid (faithfulness
joins contexts into one blob; context recall judges the gold reference
against that blob) but ranks nothing; context precision is RANK-SENSITIVE
(average precision over per-context verdicts in retrieval order), so its
mean only counts `exact` rows. A `drift` class (neither same order nor same
chunk set — the corpus or config moved since the base run) writes an n-a row
rather than judging stale text, and never re-judges (the replay is
deterministic, so a rerun would only drift again).

Telemetry: ragas phones home through `track()` (batched upstream posts) —
this module sets `RAGAS_DO_NOT_TRACK=true` BEFORE any ragas import, keeping a
judged run offline-silent.
"""

from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Telemetry off BEFORE ragas is ever imported (its `do_not_track()` reads the
# env at first use and caches it): a judged run never launches posts.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from openai import AsyncOpenAI

from rag_core.config import resolve_api_key
from rag_core.embeddings import TransportError, should_retry
from rag_core.interfaces import Chunk

DEFAULT_RETRIES = 3  # burst-429 + transient-upstream retry budget (ADR-0002)
DEFAULT_TIMEOUT = 60.0  # seconds per judge request
DEFAULT_MAX_TOKENS = 4096  # ragas's 1024 default truncates real-context structured JSON
BACKOFF_CAP = 30.0  # the same saturation the other adapters use
DEFAULT_TOP_K = 8  # fallback only; the ledger row's own fingerprint length is used

# The sidecar's column contract: row identity + the three metric names ragas
# uses + the replay verdict that scopes the context_precision rank sensitivity.
RAGAS_COLUMNS = (
    "financebench_id",
    "mode",
    "config",
    "question",
    "type",
    "faithfulness",
    "context_recall",
    "context_precision",
    "context_replay",
)

RAGAS_METRICS = ("faithfulness", "context_recall", "context_precision")
NA = "n-a"  # a metric cell that is not applicable (drift text, empty text, NaN)


def ragas_csv_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) sidecar CSV the three judged metrics append to."""
    return Path(results_dir) / f"{config_name}_{mode}_ragas.csv"


def ragas_manifest_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) cumulative manifest recording each ragas pass."""
    return Path(results_dir) / f"{config_name}_{mode}_ragas_manifest.json"


# --- the judge transport bridge ------------------------------------------------


def _clip(text: str, limit: int = 500) -> str:
    return text[:limit]


def _response_is_empty(response: Any) -> bool:
    """True for a 200 whose first choice carries NO message body: content
    empty/whitespace and no tool calls (a present-but-`None` message cannot be
    inspected and is NOT flagged). The next parse re-ask MUST send a non-empty
    message — OpenRouter 400s the poisoned thread otherwise ("must have
    non-empty content") — so this shape classifies 502: a fresh identical
    request plausibly survives, while the poisoned one deterministically
    cannot."""
    choices = getattr(response, "choices", None)
    if not choices:
        return False
    message = getattr(choices[0], "message", None)
    if message is None:
        return False
    content = getattr(message, "content", None)
    text = str(content or "")
    return not text.strip() and not getattr(message, "tool_calls", None)


def _bridge_transport_error(exc: BaseException) -> TransportError:
    """The openai-SDK exception of one judge call, translated into the shared
    `TransportError` taxonomy (ADR-0002) — no new retry classes invented.

    - `APIStatusError` keeps its HTTP status (429/5xx classify through the
      shared `TRANSIENT_STATUSES`; other 4xx never retry).
    - `APITimeoutError` (the SDK gives it no status) maps to the 408 timeout
      class — the transient "a fresh identical request can plausibly survive"
      family.
    - plain connection failures map to the 502 flicker class.
    The detail carries the SDK message AND the response body JSON — OpenRouter
    announces a DAILY quota as `...free-models-per-day...` inside that JSON,
    so the shared classifier's `"per-day" in detail` test keeps working.
    """
    import openai

    pieces: list[str] = []
    message = getattr(exc, "message", None)
    if message:
        pieces.append(str(message))
    body = getattr(exc, "body", None)
    if isinstance(body, (dict, list)):
        pieces.append(_clip(json.dumps(body, default=str)))
    elif body is not None:
        pieces.append(_clip(str(body)))
    detail = "; ".join(pieces) if pieces else str(exc)
    if isinstance(exc, openai.APITimeoutError):
        return TransportError(408, _clip(f"judge request timed out: {detail or exc}"))
    status = int(getattr(exc, "status_code", None) or 0)
    if not status:
        return TransportError(502, _clip(f"judge connection failed: {detail or exc}"))
    return TransportError(status, _clip(detail or str(exc)))


class _JudgeCompletions:
    """The bridged `chat.completions` namespace the judge client exposes.

    `create` delegates to the REAL SDK call exactly once per attempt, then
    either the body carries the expected `choices` (the 200 shape ragas's JSON
    mode — and the shared `llm.py` adapter — both require), or the failure
    becomes a `TransportError` and the shared `should_retry` classifier — and
    nothing else — decides whether to back off and retry. Every attempt
    (fresh or retried) is counted on the owning engine, so run records carry
    the exact hosted-call count.
    """

    def __init__(
        self,
        real_create: Callable[..., Awaitable[Any]],
        *,
        retries: int,
        sleeper: Callable[[float], Awaitable[None]],
        counters: dict[str, int],
    ) -> None:
        self._real_create = real_create
        self._retries = max(0, int(retries))
        self._sleeper = sleeper
        self._counters = counters

    async def create(self, *args: Any, **kwargs: Any) -> Any:
        """One judge chat completion taken through the shared retry policy."""
        import openai

        last_error: TransportError | None = None
        for attempt in range(self._retries + 1):
            self._counters["judge_calls"] += 1
            response: Any = None
            try:
                response = await self._real_create(*args, **kwargs)
            except (openai.APIStatusError, openai.APIConnectionError) as exc:
                last_error = _bridge_transport_error(exc)
            else:
                choices = getattr(response, "choices", None)
                if not choices:
                    last_error = TransportError(
                        502, _clip(f"judge body unusable (no choices): {response!r}")
                    )
                elif _response_is_empty(response):
                    last_error = TransportError(
                        502, _clip(f"judge returned EMPTY content: {response!r}")
                    )
                else:
                    return response
            assert last_error is not None
            if not should_retry(last_error, attempt, self._retries):
                raise last_error
            self._counters["judge_retries"] += 1
            await self._sleeper(min(BACKOFF_CAP, 2.0 ** (attempt + 1)))
        raise last_error if last_error else TransportError(0, "unreachable retry loop")


class _JudgeChat:
    """The `client.chat` namespace instructor binds:
    `client.chat.completions.create` — the only attribute ragas touches."""

    def __init__(self, completions: _JudgeCompletions) -> None:
        self.completions = completions


class JudgeClient(AsyncOpenAI):
    """The judge endpoint: a REAL `AsyncOpenAI` subclass — ragas 0.4.3's plain
    constructor shape, and the exact client `instructor.from_openai` insists
    on — whose chat route is bridged through the shared ADR-0002 retry policy.

    The OpenAI SDK's own retry machinery is DISABLED (`max_retries=0`): two
    competing retries would quietly multiply hosted calls and elude the
    count, so this bridge is the judge's only transport-retry owner. `chat`
    is overridden to hand instructor a fixed namespace that round-trips every
    completion create through `_JudgeCompletions`; nothing else departs from
    the stock SDK client, `isinstance(client, AsyncOpenAI)` holds, and no key
    material is ever printed, logged, or stored here.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        retries: int = DEFAULT_RETRIES,
        timeout: float = DEFAULT_TIMEOUT,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            # the repo's OpenAI-style base_url convention (bare addresses name
            # the host; the compatible chat route lives under /v1)
            base_url = f"{base_url}/v1"
        self.model = str(model)
        self.retries = max(0, int(retries))
        self._counters: dict[str, int] = {"judge_calls": 0, "judge_retries": 0}
        self._sleeper = sleeper if sleeper is not None else asyncio.sleep
        self._bridged: _JudgeChat | None = None
        super().__init__(  # the plain AsyncOpenAI construction — key never logged
            base_url=base_url,
            api_key=api_key,
            timeout=float(timeout),
            max_retries=0,  # the bridge owns all retries (single policy, ADR-0002)
        )

    @property
    def chat(self) -> _JudgeChat:  # type: ignore[override]
        if self._bridged is None:
            completions = _JudgeCompletions(
                super().chat.completions.create,  # the stock SDK resource
                retries=self.retries,
                sleeper=self._sleeper,
                counters=self._counters,
            )
            self._bridged = _JudgeChat(completions)
        return self._bridged

    @property
    def counters(self) -> dict[str, int]:
        """Exact hosted-call counts (attempts) and retry attempts so far."""
        return dict(self._counters)


# --- the judge engine ----------------------------------------------------------


class RagasJudge:
    """The three collections metrics over one judge LLM, engine-shaped.

    `score` is one row's awaitable verdict: the three `ascore` calls in order,
    each returning a ragas `MetricResult` — a 0..1 value, or NaN where ragas
    yields nothing (e.g. faithfulness over an answer with no statements).
    Beyond the ragas contract, `calls`/`retries` expose the bridge's exact
    hosted counts and `model` names the judge for run records (never a key).
    """

    def __init__(self, client: JudgeClient, llm: Any, metrics: dict[str, Any]) -> None:
        self.client = client
        self.llm = llm
        self.metrics = metrics

    @property
    def model(self) -> str:
        return str(getattr(self.client, "model", ""))

    @property
    def calls(self) -> int:
        return int(self.client.counters["judge_calls"])

    @property
    def retries(self) -> int:
        return int(self.client.counters["judge_retries"])

    async def score(
        self, *, user_input: str, response: str, retrieved_contexts: list[str], reference: str
    ) -> dict[str, float]:
        """The row's three metric verdicts (NaN where ragas yields none)."""
        faithful = await self.metrics["faithfulness"].ascore(
            user_input=user_input, response=response, retrieved_contexts=retrieved_contexts
        )
        recall = await self.metrics["context_recall"].ascore(
            user_input=user_input,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
        )
        precision = await self.metrics["context_precision"].ascore(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )
        verdicts: dict[str, float] = {}
        for name, result in (
            ("faithfulness", faithful),
            ("context_recall", recall),
            ("context_precision", precision),
        ):
            value = float(result.value)
            verdicts[name] = value if math.isfinite(value) else float("nan")
        return verdicts


def judge_from_config(
    config: Mapping[str, Any],
    *,
    sleeper: Callable[[float], Awaitable[None]] | None = None,
) -> RagasJudge:
    """The judge the config's `eval.judge_llm` block describes — its OWN block.

    Provider details live only here (ADR-0001): base_url (normalized by the
    repo's OpenAI-style /v1 rule), model, temperature PINNED to 0 regardless
    of the block (ragas's own default is 0.01 — determinism pins it), the
    retry budget, the per-request timeout, and the API key resolved through
    the block (literal `api_key` wins, else the `api_key_env` indirection —
    the key is never printed, logged, or stored). Judging is an LLM-only pass:
    the `eval.embeddings` block exists but is unbound this milestone.
    """
    from ragas.llms import llm_factory

    block = (config.get("eval") or {}).get("judge_llm") or {}
    base_url = block.get("base_url")
    model = block.get("model")
    if not base_url or not model:
        raise ValueError(
            "eval.judge_llm is not usable: the block needs a base_url and a model "
            "(its OWN endpoint — never tied to serving.llm)"
        )
    api_key = resolve_api_key(block)
    if not api_key:
        raise ValueError(
            "eval.judge_llm resolves no API key — set api_key_env (or a secrets.yaml "
            "api_key); the key itself is never printed or logged"
        )
    client = JudgeClient(
        str(base_url),
        str(model),
        api_key=api_key,
        retries=int(block.get("retries") or DEFAULT_RETRIES),
        timeout=float(block.get("timeout") or DEFAULT_TIMEOUT),
        sleeper=sleeper,
    )
    # ragas's own InstructorModelArgs default max_tokens=1024 TRUNCATES the judge's
    # structured JSON on real 10-K contexts mid-generation (live finding, ticket 08
    # smoke: IncompleteOutputException → judge-error). The generation cap is the
    # judge block's OWN budget; 4096 is the ragas-docstring-recommended floor.
    llm = llm_factory(
        str(model),
        provider="openai",
        client=client,
        temperature=0.0,
        max_tokens=int(block.get("max_tokens") or DEFAULT_MAX_TOKENS),
    )
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

    if not isinstance(llm, InstructorBaseRagasLLM):
        raise ValueError(
            f"judge construction failed: {type(llm).__name__} is not the modern "
            "InstructorBaseRagasLLM (the deprecated wrapper path must not appear)"
        )
    metrics: dict[str, Any] = {
        "faithfulness": Faithfulness(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "context_precision": ContextPrecision(llm=llm),
    }
    return RagasJudge(client=client, llm=llm, metrics=metrics)


# --- row → ragas Sample mapping ------------------------------------------------


def row_sample(row: Mapping[str, Any], contexts: Sequence[str]) -> Any:
    """One ragas `SingleTurnSample` out of one ledger row + replayed contexts.

    The mapping: user_input = the Question's text, response = the ANSWER the
    base run produced, retrieved_contexts = the replayed chunk texts in
    retrieval order, reference = the gold answer. Reference-based: the judged
    retrieval quality is claimed against the gold answer, not the model's.
    """
    from ragas.dataset_schema import SingleTurnSample

    return SingleTurnSample(
        user_input=str(row["question"]),
        retrieved_contexts=[str(context) for context in contexts],
        response=str(row["answer"]),
        reference=str(row["gold_answer"]),
    )


def ragas_dataset(samples: Sequence[Any]) -> Any:
    """The rows bundled as ragas's collections `EvaluationDataset` (modern API)."""
    from ragas.dataset_schema import EvaluationDataset

    return EvaluationDataset(samples=list(samples))


# --- context fingerprint replay ------------------------------------------------


def stored_pairs(row: Mapping[str, Any]) -> list[tuple[str, int]]:
    """The ledger row's retrieval fingerprint: (doc_name, served page) pairs in
    rank order (the `doc:page` ;-joined column the base CSV contract keeps)."""
    pairs: list[tuple[str, int]] = []
    for item in str(row.get("retrieved_pages") or "").split(";"):
        doc, _, page = item.rpartition(":")
        if doc and page:
            pairs.append((doc, int(page)))
    return pairs


def replay_class(chunks: Sequence[Chunk], row: Mapping[str, Any]) -> str:
    """How the replayed chunks compare with the ledger row's fingerprint:

    - `exact`: identifiers AND order match — every metric valid; context
      precision counts (its only rank-honest input).
    - `set`: same (doc, page) multiset, different order — Qdrant's RRF
      equal-score ties may replay differently across restarts. The rank-blind
      metrics (faithfulness joins the contexts into one blob; context recall
      judges the gold against that blob) stay valid; context precision is
      rank-sensitive, so its summary mean does not count `set` rows.
    - `drift`: neither — the corpus or config moved since the base run; the
      row is written never-rewritten with n-a metrics instead of judging
      stale text (and never re-judged: the replay is deterministic).
    """
    replay = [(str(chunk.doc_name), int(chunk.page)) for chunk in chunks]
    stored = stored_pairs(row)
    if replay == stored:
        return "exact"
    if sorted(replay) == sorted(stored):
        return "set"
    return "drift"


# --- artifact mechanics: the sidecar CSV ---------------------------------------


def judged_keys(csv_path: Path | str) -> set[tuple[str, str]]:
    """The (financebench_id, mode) ragas rows already judged — the resume set."""
    from rag_core.eval import read_csv_rows

    return {
        (row["financebench_id"], row["mode"])
        for row in read_csv_rows(csv_path)
        if row.get("financebench_id")
    }


def append_ragas_row(csv_path: Path | str, row: Mapping[str, str]) -> None:
    """Append one ragas row; the header is written only with the first row ever."""
    path = Path(csv_path)
    fresh_file = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=RAGAS_COLUMNS, extrasaction="raise")
        if fresh_file:
            writer.writeheader()
        writer.writerow(dict(row))


def _format_metric(value: Any) -> str:
    """One metric cell: a finite 0..1 float to 4 decimals, everything else n-a."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return NA
    return f"{number:.4f}" if math.isfinite(number) else NA


# --- the summary merge ---------------------------------------------------------


def _ragas_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-metric mean/coverage over one row group, rank-aware.

    faithfulness/context_recall are rank-blind (joined blobs): every replay
    class with a finite value counts. context_precision is rank-sensitive:
    ONLY `exact` rows count (a `set` row's retrieval order is not the
    fingerprint's order). NaN cells and n-a rows report their counts too.
    """
    block: dict[str, Any] = {}
    for name in RAGAS_METRICS:
        values: list[float] = []
        na = 0
        for row in rows:
            raw = str(row.get(name) or "").strip()
            value: float | None = None
            try:
                candidate = float(raw)
            except ValueError:
                candidate = None
            if candidate is not None and math.isfinite(candidate):
                value = candidate
            if value is not None and name == "context_precision" and str(
                row.get("context_replay") or ""
            ) != "exact":
                value = None  # rank-sensitive metric, unranked order: no precision
            if value is None:
                na += 1
            else:
                values.append(value)
        block[name] = {
            "mean": (sum(values) / len(values)) if values else None,
            "ranked": len(values),
            "na": na,
        }
    block["context_replay"] = {
        "exact": sum(1 for row in rows if str(row.get("context_replay") or "") == "exact"),
        "set": sum(1 for row in rows if str(row.get("context_replay") or "") == "set"),
        "drift": sum(1 for row in rows if str(row.get("context_replay") or "") == "drift"),
    }
    return block


def summarize_ragas(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The ragas summary block: per-question-type + overall means with coverage
    counts, and the replay-class ledger of the contexts actually judged."""
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(row.get("type") or "")].append(row)
    overall = _ragas_means(rows)
    return {
        "rows": len(rows),
        "by_question_type": {
            question_type: _ragas_means(type_rows)
            for question_type, type_rows in sorted(by_type.items())
        },
        "overall": overall,
    }


def merge_with_summary(
    summary: Mapping[str, Any], ragas_summary: Mapping[str, Any]
) -> dict[str, Any]:
    """The base summary extended with the `ragas` block (the base block's shape
    and values are untouched — the qualitative layer rides after them)."""
    merged = dict(summary)
    merged["ragas"] = dict(ragas_summary)
    return merged


def format_ragas_summary(ragas_summary: Mapping[str, Any]) -> str:
    """The console lines under the eval summary (ASCII-safe), one per group."""
    def line(label: str, block: Mapping[str, Any], suffix: str = "") -> str:
        def mean(name: str, entry: Mapping[str, Any] | None = None) -> str:
            entry = (entry or block).get(name) or {}
            value = (entry or {}).get("mean")
            return "-" if value is None else f"{value * 100:.1f}%"

        judged = block["faithfulness"]["ranked"] + block["faithfulness"]["na"]
        replay = block["context_replay"]
        return (
            f"{label:<20} {judged:>4} faith {mean('faithfulness'):>6} "
            f"recall {mean('context_recall'):>6} prec {mean('context_precision'):>6} "
            f"| rank counts {block['faithfulness']['ranked']}/"
            f"{block['context_precision']['ranked']} (faith/prec) "
            f"| replay e/s/d {replay['exact']}/{replay['set']}/{replay['drift']}{suffix}"
        )

    lines = [f"== ragas — rows judged so far: {ragas_summary['rows']} =="]
    for question_type, block in ragas_summary["by_question_type"].items():
        lines.append(line(question_type, block))
    lines.append(line("overall", ragas_summary["overall"]))
    return "\n".join(lines)


# --- the pass runner -----------------------------------------------------------


def _now(now: Callable[[], datetime] | None = None) -> str:
    stamp = (now or (lambda: datetime.now(timezone.utc)))()
    return stamp.isoformat(timespec="seconds")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _stop_reason(error: BaseException) -> tuple[str, str]:
    """The clean-stop verdict for the exception a row's judging raised.

    The shared taxonomy (ADR-0002): the bridge's `TransportError` carried
    through ragas/instructor's parse-retry wrapper (`InstructorRetryException`
    holds it as `__cause__`) classifies by its own status/detail — a
    DAILY-quota 429 stops the pass cleanly keeping rows; an exhausted
    transient budget stops it as a loud transport error. Anything WITHOUT a
    TransportError cause (the judge model failing structurally, a seam bug) is
    a judge-error.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TransportError):
            detail = str(current)[:400]
            if current.status == 429 and "per-day" in current.detail:
                return "daily-quota-429", detail
            if "judge returned EMPTY content" in detail or (
                current.status == 400 and "must have non-empty content" in detail
            ):
                # structurally broken judge behavior: the EMPTY-content body
                # (and the poisoned thread it produces) cannot be fixed by a
                # retry — the row becomes a skip-and-record judge error.
                return "judge-error", detail
            return "transport-error", detail
        current = current.__cause__ or current.__context__ or None
    return "judge-error", f"{type(error).__name__}: {error}"[:400]


def run_ragas(
    config: Mapping[str, Any],
    *,
    mode: str,
    ids: Sequence[str],
    results_dir: Path | str,
    retriever: Any | None = None,
    judge_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    now: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Judge one mode's completed eval rows with the three ragas metrics.

    Resumable and append-only: base rows whose (financebench_id, mode) ragas
    row already exists are skipped; the rest are judged in ledger order —
    chunks replayed offline first (fingerprint class recorded), then the
    metrics' judge calls under the shared retry policy. A daily-quota 429
    stops CLEANLY with every completed row kept and the remaining ids
    recorded; a judge-SHAPED structural failure (empty-content body, the
    poisoned thread it produces) records ITS row n-a and continues — a retry
    cannot fix it and the other rows stay judgeable; genuine transport
    failures stop loudly (the CLI maps both to a non-zero exit). Returns the
    pass record (counts, stop, paths) — never a key. The retriever is the
    same engine the base run answered with (tests inject fakes; the live path
    re-uses `run_eval`'s engine so the embed cache replays every question at
    zero hosted cost).
    """
    from rag_core.eval import read_csv_rows, summarize, write_manifest

    config_name = str(getattr(config, "name", "unnamed"))
    results_dir = Path(results_dir)
    base_csv = results_dir / f"{config_name}_{mode}.csv"
    base_rows = read_csv_rows(base_csv)
    in_play = {str(fid) for fid in ids}
    scoped = [row for row in base_rows if str(row["financebench_id"]) in in_play]
    ragas_path = ragas_csv_path(results_dir, config_name, mode)
    already_judged = judged_keys(ragas_path)
    todo = [row for row in scoped if (str(row["financebench_id"]), mode) not in already_judged]
    print(
        f"== ragas pass — config={config_name} | mode={mode} | ledger rows: {len(scoped)} "
        f"(previously judged: {len(scoped) - len(todo)}; to judge: {len(todo)}) =="
    )

    record: dict[str, Any] = {
        "date": _now(now),
        "config": config_name,
        "mode": mode,
        "ledger_rows_in_play": len(scoped),
        "rows_judged": 0,
        "rows_already_judged": len(scoped) - len(todo),
        "rows_drift": 0,
        "rows_text_missing": 0,
        "rows_judge_error": 0,
        "judge_error_ids": [],
        "judge_error_detail": "",
        "judge_calls": 0,
        "judge_retries": 0,
        "stop": {"reason": "completed", "detail": ""},
        "remaining_fids": [],
    }
    if not todo:
        return record

    if retriever is None:
        from rag_core import retrieval as retrieval_module

        retriever = retrieval_module.retriever_from_config(config)
    engine = judge_factory(config) if judge_factory is not None else judge_from_config(config)
    record["judge_model"] = engine.model

    async def _pass() -> None:
        for position, row in enumerate(todo, start=1):
            fid = str(row["financebench_id"])
            verdict = ""  # set by the replay below; a pre-replay error leaves it empty
            try:
                fingerprint = stored_pairs(row)
                chunks = retriever.retrieve(
                    str(row["question"]),
                    mode=mode,
                    # the ledger row's own k — replay exactly the recorded run
                    top_k=max(1, len(fingerprint)),
                )
                verdict = replay_class(chunks, row)
                answer_text = str(row.get("answer") or "")
                gold_text = str(row.get("gold_answer") or "")
                if verdict == "drift" or not answer_text.strip() or not gold_text.strip():
                    if verdict == "drift":
                        record["rows_drift"] += 1
                    else:
                        record["rows_text_missing"] += 1
                    append_ragas_row(
                        ragas_path,
                        {
                            "financebench_id": fid,
                            "mode": mode,
                            "config": config_name,
                            "question": str(row["question"]),
                            "type": str(row.get("type") or ""),
                            "faithfulness": NA,
                            "context_recall": NA,
                            "context_precision": NA,
                            "context_replay": verdict,
                        },
                    )
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        f"not judged: {'replay drift' if verdict == 'drift' else 'empty text'}"
                    )
                    continue
                samples = [row_sample(row, [chunk.text for chunk in chunks])]
                dataset = ragas_dataset(samples)
                sample = dataset.samples[0]
                verdicts = await engine.score(
                    user_input=str(sample.user_input),
                    response=str(sample.response),
                    retrieved_contexts=list(sample.retrieved_contexts or []),
                    reference=str(sample.reference),
                )
                append_ragas_row(
                    ragas_path,
                    {
                        "financebench_id": fid,
                        "mode": mode,
                        "config": config_name,
                        "question": str(row["question"]),
                        "type": str(row.get("type") or ""),
                        "faithfulness": _format_metric(verdicts["faithfulness"]),
                        "context_recall": _format_metric(verdicts["context_recall"]),
                        "context_precision": _format_metric(verdicts["context_precision"]),
                        "context_replay": verdict,
                    },
                )
                record["rows_judged"] += 1
                print(
                    f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                    f"replay {verdict} | faith {verdicts['faithfulness']:.4f} "
                    f"| recall {verdicts['context_recall']:.4f} "
                    f"| prec {verdicts['context_precision']:.4f}"
                )
            except Exception as exc:  # noqa: BLE001 — the stop verdict classifies below
                reason, detail = _stop_reason(exc)
                if reason == "judge-error":
                    # A structurally broken judge response poisons only ITS row:
                    # record the row n-a and continue — a fresh attempt cannot
                    # un-poison the thread, and the window's remaining rows stay
                    # judgeable instead of one bad row ending every rerun.
                    record["rows_judge_error"] += 1
                    record["judge_error_ids"].append(fid)
                    record["judge_error_detail"] = detail
                    append_ragas_row(
                        ragas_path,
                        {
                            "financebench_id": fid,
                            "mode": mode,
                            "config": config_name,
                            "question": str(row["question"]),
                            "type": str(row.get("type") or ""),
                            "faithfulness": NA,
                            "context_recall": NA,
                            "context_precision": NA,
                            "context_replay": verdict,
                        },
                    )
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        f"judge-error skipped (pass continues): {_clip(detail, 120)}"
                    )
                    continue
                record["stop"] = {"reason": reason, "detail": detail}
                record["remaining_fids"] = [
                    str(candidate["financebench_id"]) for candidate in todo[position - 1 :]
                ]
                print(
                    f"STOP ({reason}) after {record['rows_judged']} judged rows: {detail} — "
                    f"{len(record['remaining_fids'])} rows remain; rerun the same "
                    "--ragas command to resume."
                )
                return

    started = time.perf_counter()
    asyncio.run(_pass())
    record["elapsed_s"] = round(time.perf_counter() - started, 1)
    record["judge_calls"] = engine.calls
    record["judge_retries"] = engine.retries

    ragas_rows = [row for row in read_csv_rows(ragas_path) if row.get("financebench_id")]
    ragas_summary = summarize_ragas(ragas_rows)
    record["ragas_summary"] = ragas_summary
    summary_path = results_dir / f"{config_name}_{mode}_summary.json"
    base_summary = summarize(
        read_csv_rows(base_csv),
        config_name=config_name,
        mode=mode,
        top_k=int((config.get("retrieval") or {}).get("top_k") or DEFAULT_TOP_K),
    )
    _write_json(summary_path, merge_with_summary(base_summary, ragas_summary))
    if ragas_rows:
        print(format_ragas_summary(ragas_summary))
    if record["stop"]["reason"] == "daily-quota-429":
        print(
            "STOP: judge daily quota reached — ragas rows judged so far are kept "
            "(append-only); rerun the same --ragas command to resume."
        )

    manifest_path = ragas_manifest_path(results_dir, config_name, mode)
    write_manifest(
        manifest_path,
        record={
            **{k: v for k, v in record.items() if k != "ragas_summary"},
            "csv": str(ragas_path),
            "summary": str(summary_path),
        },
        base={
            "config": config_name,
            "mode": mode,
            "judge_model": record.get("judge_model", ""),
            "resume_key": "(financebench_id, mode)",
            "metrics": list(RAGAS_METRICS),
        },
    )
    record["csv"] = str(ragas_path)
    record["summary"] = str(summary_path)
    record["manifest"] = str(manifest_path)
    return record
