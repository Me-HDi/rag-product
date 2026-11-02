"""The judged suite behind the eval command (ticket 01, spec eval-suite-retool).

The judged metrics are computed on `ragas==0.4.3`'s MODERN collections API:

- `Faithfulness` — the ANSWER judged over the contexts replayed offline from
  the ledger's retrieval fingerprints (unchanged metric, replay-gated).
- `FactualCorrectness` instantiated twice — `mode="precision"` for
  `answer_precision` and `mode="recall"` for `answer_recall` — judged DIRECTLY
  over the stored answer against the gold answer, with no contexts involved:
  a replay drift never blocks the answer metrics, only faithfulness is
  replay-gated. The retired judged retrieval metrics (`context_recall`,
  `context_precision`) are no longer computed anywhere — judged calls buy
  answer quality, not a duplicate of the deterministic retrieval numbers.

Claim-decomposition granularity is the judge block's OPTIONAL `atomicity` /
`coverage` keys — passed through to both FactualCorrectness instances when set
(checked against the library's low/high vocabulary at construction), the
library's own defaults whenever the block stays silent (call-spend honesty).

The judge is a plain AsyncOpenAI-compatible construction built ONLY from the
config's `eval.judge_llm` block — its own provider/base_url/model/key-env
resolution, never coupled to `serving.llm` (ADR-0001). Temperature is PINNED
to 0 (determinism like the answering adapters).

Transport (ADR-0002, the shared `should_retry` family — no new retry
taxonomy): the judge rides a real `AsyncOpenAI` subclass whose chat route is
bridged through the ONE retry policy the repo already has. Every judge HTTP
call is translated into the repo's `TransportError` (status code plus
message/body detail — the OpenRouter daily-quota phrase `per-day` survives
inside the body JSON) and retried ONLY when the shared classifier says so:
burst 429s and transient upstream failures (408/425/500/502/503/504, plus an
HTTP-200 body without the expected `choices` → 502-class) back off
exponentially (2s, 4s, 8s… capped 30s) within the judge block's own `retries`
budget; a DAILY-quota 429 is raised immediately — the pass stops cleanly,
keeping every completed row resumable by appending judged rows per
`(financebench_id, mode)`.

Instructor (the structured-output library ragas 0.4.3 builds on) owns its own
budget for the judge's MALFORMED structured output: its tenacity loop
(default `max_retries=3`) retries only parse/validation classes — a fresh
identical request with the error context appended — and its transport errors
are re-raised as-is, surfacing wrapped in `InstructorRetryException` with the
bridge's `TransportError` as `__cause__`. The runner unwraps that cause
instead of trusting the wrapper: two retry owners, two different bounded
budgets — parse re-asks are instructor's, transport retries are ours.

Per-row cost: eight judge calls at most — 2 for faithfulness (statement
generation + NLI verdicts over the joined contexts), 2 for answer precision
(decompose the response + NLI against the reference), and 4 for answer recall
(both directions: the response and the reference are decomposed and
cross-verified). A staged pass paces itself through the same free-tier quota
the eval ledger was charged for.

Artifact shapes: a per-(config, mode) judge sidecar CSV
`<config>_<mode>_judge.csv` appended keyed by (financebench_id, mode) —
reruns skip already-judged rows and judge only the missing ones — with BOTH
summary surfaces re-rendered from ONE summary dict each pass (ticket 04):
the canonical JSON re-merged with a `judge` block (per-question-type and
overall means with ranked/na coverage counts) AND the human summary CSV
re-written with the judged means beside their coverage counts, both from the
same dict, plus a cumulative `<config>_<mode>_judge_manifest.json` carrying
each pass record. The console prints the ONE summary table whose column set
matches the summary CSV (`eval_summary.format_summary`; its judged lines
refreshed over the deterministic-only pass's print — the separate judged
console block is dead). The ledger stays the source of truth for the
deterministic + answer columns; the report surface lands in a later ticket.

Judged row paper contract: `context_replay` records how the judged contexts
were reconstructed — the base CSV stores only retrieval FINGERPRINTS
(doc/page), never chunk bodies, so contexts are replayed with the repo's own
offline machinery (`retrieval.retriever_from_config` over the sha256 embed
cache; dense is EXACT-match to the ledger at zero hosted cost). An `exact`
class keeps every metric valid; faithfulness joins the contexts into one
blob, so a `set` class (RRF equal-score ties replaying in a different order —
Qdrant tie-order nondeterminism) stays valid for it too. A `drift` class
(neither same order nor same chunk set — the corpus or config moved since the
base run) never judges stale text: only faithfulness reads n-a there — the
answer metrics still judge the stored texts — and the row is never re-judged
(the replay is deterministic, so a rerun would only drift again).

n-a cells: a judged cell without a finite 0..1 verdict reads `n-a`. Rows not
exercising the judged capabilities — the insufficiency escape or an empty
stored/gold text — are appended n-a WITHOUT replay or judge spend (a refusal
is recorded as "not exercised", never as a zero). A judge-shaped structural
failure (e.g. the empty-content body) records ITS row n-a and continues the
pass; only transport failures and the daily-quota 429 stop it.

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

from rag_core import reporting
from rag_core.config import resolve_api_key
from rag_core.embeddings import TransportError, should_retry
from rag_core.eval_summary import format_summary, summary_csv_path, write_summary_csv
from rag_core.interfaces import Chunk

DEFAULT_RETRIES = 3  # burst-429 + transient-upstream retry budget (ADR-0002)
DEFAULT_TIMEOUT = 60.0  # seconds per judge request
DEFAULT_MAX_TOKENS = 4096  # ragas's 1024 default truncates real-context structured JSON
BACKOFF_CAP = 30.0  # the same saturation the other adapters use
DEFAULT_TOP_K = 8  # fallback only; the ledger row's own fingerprint length is used

# The judge sidecar's column contract (exact, ordered): row identity + the
# three judged metric names + the replay verdict that renders the faithfulness
# row readable (drift rows carry n-a faithfulness with real answer metrics).
JUDGE_COLUMNS = (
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

JUDGE_METRICS = ("faithfulness", "answer_precision", "answer_recall")

# The claim-decomposition granularity knobs the judge block MAY carry: both
# FactualCorrectness instances honor them. Library vocabulary, checked at
# construction — a mis-typed block must fail before any judge call is spent.
FACTUAL_KNOBS: dict[str, tuple[str, ...]] = {
    "atomicity": ("low", "high"),
    "coverage": ("low", "high"),
}

NA = "n-a"  # a metric cell that is not applicable (gated row, empty text, NaN)


def judge_csv_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) judge sidecar CSV the three judged metrics append to."""
    return Path(results_dir) / f"{config_name}_{mode}_judge.csv"


def judge_manifest_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) cumulative manifest recording each judged pass."""
    return Path(results_dir) / f"{config_name}_{mode}_judge_manifest.json"


# --- the judge transport bridge -------------------------------------------------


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


# --- the judge engine -----------------------------------------------------------


class JudgeEngine:
    """The judged metrics over one judge LLM, engine-shaped.

    `score` is one row's awaitable verdict: `answer_precision` /
    `answer_recall` from the stored texts (FactualCorrectness — no contexts
    involved), plus `faithfulness` over the replayed contexts WHEN they are
    given (`None` marks a context-invalid row — a drifted replay judged
    nothing with contexts; its faithfulness reads NaN without a judge call).
    Each verdict is a ragas `MetricResult` — a 0..1 value, or NaN where ragas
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
        self,
        *,
        user_input: str,
        response: str,
        reference: str,
        retrieved_contexts: list[str] | None = None,
    ) -> dict[str, float]:
        """The row's metric verdicts (NaN where ragas yields none or the row is
        context-gated)."""
        faithful = float("nan")
        if retrieved_contexts is not None:
            faithful_result = await self.metrics["faithfulness"].ascore(
                user_input=user_input,
                response=response,
                retrieved_contexts=retrieved_contexts,
            )
            try:
                value = float(faithful_result.value)
            except (TypeError, ValueError, AttributeError):
                value = float("nan")
            faithful = value if math.isfinite(value) else float("nan")
        precision = await self.metrics["answer_precision"].ascore(
            response=response, reference=reference
        )
        recall = await self.metrics["answer_recall"].ascore(
            response=response, reference=reference
        )
        verdicts: dict[str, float] = {"faithfulness": faithful}
        for name, result in (("answer_precision", precision), ("answer_recall", recall)):
            try:
                value = float(result.value)
            except (TypeError, ValueError, AttributeError):
                value = float("nan")
            verdicts[name] = value if math.isfinite(value) else float("nan")
        return verdicts


def _factual_kwargs(block: Mapping[str, Any]) -> dict[str, str]:
    """The judge block's claim-decomposition granularity knobs for both
    FactualCorrectness instances — passed through ONLY when set (the library's
    own defaults must win whenever the block stays silent), values checked
    against the library's low/high vocabulary so a mis-typed block fails at
    construction instead of mid-window."""
    knobs: dict[str, str] = {}
    for key, vocabulary in FACTUAL_KNOBS.items():
        if block.get(key) is None or str(block.get(key) or "") == "":
            continue
        value = str(block[key])
        if value not in vocabulary:
            allowed = " / ".join(vocabulary)
            raise ValueError(
                f"eval.judge_llm.{key} must be one of {allowed}, got {value!r} — the "
                "claim-decomposition granularity speaks the library's vocabulary"
            )
        knobs[key] = value
    return knobs


def judge_from_config(
    config: Mapping[str, Any],
    *,
    sleeper: Callable[[float], Awaitable[None]] | None = None,
) -> JudgeEngine:
    """The judge the config's `eval.judge_llm` block describes — its OWN block.

    Provider details live only here (ADR-0001): base_url (normalized by the
    repo's OpenAI-style /v1 rule), model, temperature PINNED to 0 regardless
    of the block (ragas's own default is 0.01 — determinism pins it), the
    retry budget, the per-request timeout, and the API key resolved through
    the block (literal `api_key` wins, else the `api_key_env` indirection —
    the key is never printed, logged, or stored). The judged metrics: plain
    `Faithfulness` plus `FactualCorrectness` in the two answer modes
    (`precision` → `answer_precision`, `recall` → `answer_recall`), both
    carrying the block's OPTIONAL atomicity/coverage knobs.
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
    from ragas.metrics.collections import FactualCorrectness, Faithfulness

    if not isinstance(llm, InstructorBaseRagasLLM):
        raise ValueError(
            f"judge construction failed: {type(llm).__name__} is not the modern "
            "InstructorBaseRagasLLM (the deprecated wrapper path must not appear)"
        )
    granularity = _factual_kwargs(block)
    metrics: dict[str, Any] = {
        "faithfulness": Faithfulness(llm=llm),
        # one FactualCorrectness instance per answer mode: precision and recall
        # judge the stored answer against the gold answer — no contexts involved.
        "answer_precision": FactualCorrectness(llm=llm, mode="precision", **granularity),
        "answer_recall": FactualCorrectness(llm=llm, mode="recall", **granularity),
    }
    return JudgeEngine(client=client, llm=llm, metrics=metrics)


# --- context fingerprint replay -------------------------------------------------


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

    - `exact`: identifiers AND order match — every metric valid; faithfulness
      rides the contexts as replayed.
    - `set`: same (doc, page) multiset, different order — Qdrant's RRF
      equal-score ties may replay differently across restarts. Faithfulness
      joins the contexts into one rank-blind blob, so it stays valid over the
      set order; nothing judged here counts ranks (the judged retrieval
      metrics that needed them are retired).
    - `drift`: neither — the corpus or config moved since the base run. The
      context TEXT may be stale, so faithfulness reads n-a rather than
      judging stale text — while the stored answer vs the gold answer (no
      contexts needed) is still judged. The row is never re-judged: the
      replay is deterministic, so a rerun would only drift again.
    """
    replay = [(str(chunk.doc_name), int(chunk.page)) for chunk in chunks]
    stored = stored_pairs(row)
    if replay == stored:
        return "exact"
    if sorted(replay) == sorted(stored):
        return "set"
    return "drift"


# --- artifact mechanics: the judge sidecar CSV ----------------------------------


def judged_keys(csv_path: Path | str) -> set[tuple[str, str]]:
    """The (financebench_id, mode) judged rows already present — the resume set."""
    from rag_core.eval import read_csv_rows

    return {
        (row["financebench_id"], row["mode"])
        for row in read_csv_rows(csv_path)
        if row.get("financebench_id")
    }


def append_judge_row(csv_path: Path | str, row: Mapping[str, str]) -> None:
    """Append one judged row; the header is written only with the first row ever."""
    path = Path(csv_path)
    fresh_file = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=JUDGE_COLUMNS, extrasaction="raise")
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


# --- the judged summary block ---------------------------------------------------


def _judge_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-metric mean/coverage over one row group.

    All three judged metrics are rank-free: every finite 0..1 verdict counts —
    a `set` row's faithfulness (joined blob) and a drift row's answer
    precision/recall (judged from the stored texts) included. n-a cells are
    counted out AND up, so a small never masquerades as a rate.
    """
    block: dict[str, Any] = {}
    for name in JUDGE_METRICS:
        values: list[float] = []
        na = 0
        for row in rows:
            value: float | None = None
            try:
                candidate = float(str(row.get(name) or "").strip())
            except ValueError:
                candidate = None
            if candidate is not None and math.isfinite(candidate):
                value = candidate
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


def summarize_judge(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The judged summary block: per-question-type + overall means with coverage
    counts, and the replay-class ledger of the contexts actually replayed."""
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(row.get("type") or "")].append(row)
    overall = _judge_means(rows)
    return {
        "rows": len(rows),
        "by_question_type": {
            question_type: _judge_means(type_rows)
            for question_type, type_rows in sorted(by_type.items())
        },
        "overall": overall,
    }


def merge_with_summary(
    summary: Mapping[str, Any], judge_summary: Mapping[str, Any]
) -> dict[str, Any]:
    """The base summary extended with the `judge` block (the base block's shape
    and values are untouched — the judged layer rides after them)."""
    merged = dict(summary)
    merged["judge"] = dict(judge_summary)
    return merged


# --- the pass runner ------------------------------------------------------------


def _now(now: Callable[[], datetime] | None = None) -> str:
    stamp = (now or (lambda: datetime.now(timezone.utc)))()
    return stamp.isoformat(timespec="seconds")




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


def _record_row(
    row: Mapping[str, Any], *, mode: str, config_name: str, verdict: str,
    verdicts: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """One sidecar row: identity + the judged metrics (all n-a when no verdict
    exists — a gated row, a judge-error row) + the replay verdict."""
    def judged_metrics() -> dict[str, str]:
        """The judged cells from the engine's verdicts (n-a placeholders when
        the row is gated or structurally failed before a verdict existed)."""
        if verdicts is None:
            return {
                "faithfulness": NA,
                "answer_precision": NA,
                "answer_recall": NA,
            }
        return {
            "faithfulness": _format_metric(verdicts["faithfulness"]),
            "answer_precision": _format_metric(verdicts["answer_precision"]),
            "answer_recall": _format_metric(verdicts["answer_recall"]),
        }

    return {
        "financebench_id": str(row["financebench_id"]),
        "mode": mode,
        "config": config_name,
        "question": str(row["question"]),
        "type": str(row.get("type") or ""),
        **judged_metrics(),
        "context_replay": verdict,
    }


def run_judge(
    config: Mapping[str, Any],
    *,
    mode: str,
    ids: Sequence[str],
    results_dir: Path | str,
    retriever: Any | None = None,
    judge_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    now: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Judge one mode's completed eval rows with the judged suite.

    Resumable and append-only: base rows whose (financebench_id, mode) judge
    row already exists are skipped; the rest are judged in ledger order —
    faithfulness rides the contexts replayed offline first (fingerprint class
    recorded; a drift row's faithfulness reads n-a and never judges stale
    text), while `answer_precision` / `answer_recall` are judged from the
    stored answer vs the gold answer DIRECTLY, no contexts involved. A
    daily-quota 429 stops CLEANLY with every completed row kept and the
    remaining ids recorded; a judge-SHAPED structural failure (empty-content
    body, the poisoned thread it produces) records ITS row n-a and continues —
    a retry cannot fix it and the other rows stay judgeable; genuine transport
    failures stop loudly (the CLI maps both to a non-zero exit). Rows not
    exercising the judged capabilities (insufficiency escape, empty stored or
    gold text) are appended n-a without replay or judge spend. Returns the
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
    judge_path = judge_csv_path(results_dir, config_name, mode)
    already_judged = judged_keys(judge_path)
    todo = [row for row in scoped if (str(row["financebench_id"]), mode) not in already_judged]
    print(
        f"== judge pass — config={config_name} | mode={mode} | ledger rows: {len(scoped)} "
        f"(previously judged: {len(scoped) - len(todo)}; to judge: {len(todo)}) =="
    )

    record: dict[str, Any] = {
        "date": _now(now),
        "config": config_name,
        "mode": mode,
        "ledger_rows_in_play": len(scoped),
        "rows_judged": 0,
        "rows_already_judged": len(scoped) - len(todo),
        "rows_drift": 0,  # judged with faithfulness n-a (answer metrics are real values)
        "rows_insufficient": 0,  # the insufficiency escape: not exercised, never scored
        "rows_text_missing": 0,  # empty stored/gold text: never replayed or judged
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
            verdict = ""  # set by the replay below; a gated row records n-a instead
            try:
                answer_text = str(row.get("answer") or "")
                gold_text = str(row.get("gold_answer") or "")
                if (
                    str(row.get("insufficient") or "").strip().lower() == "true"
                    or not answer_text.strip()
                    or not gold_text.strip()
                ):
                    if not answer_text.strip() or not gold_text.strip():
                        record["rows_text_missing"] += 1
                        reason = "empty text"
                    else:
                        record["rows_insufficient"] += 1
                        reason = "insufficiency escape"
                    append_judge_row(
                        judge_path, _record_row(
                            row, mode=mode, config_name=config_name,
                            verdict=verdict or NA,
                        )
                    )
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        f"not judged: {reason}"
                    )
                    continue
                fingerprint = stored_pairs(row)
                chunks = retriever.retrieve(
                    str(row["question"]),
                    mode=mode,
                    # the ledger row's own k — replay exactly the recorded run
                    top_k=max(1, len(fingerprint)),
                )
                verdict = replay_class(chunks, row)
                if verdict == "drift":
                    record["rows_drift"] += 1
                    contexts: list[str] | None = None  # no stale text rides to the judge
                else:
                    contexts = [chunk.text for chunk in chunks]
                verdicts = await engine.score(
                    user_input=str(row["question"]),
                    response=answer_text,
                    reference=gold_text,
                    retrieved_contexts=contexts,
                )
                append_judge_row(
                    judge_path,
                    _record_row(
                        row, mode=mode, config_name=config_name, verdict=verdict,
                        verdicts=verdicts,
                    ),
                )
                record["rows_judged"] += 1
                if contexts is not None:
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        f"replay {verdict} | faith {verdicts['faithfulness']:.4f} "
                        f"| prec {verdicts['answer_precision']:.4f} "
                        f"| recall {verdicts['answer_recall']:.4f}"
                    )
                else:
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        f"replay drift | faith n-a (stale text never judged) "
                        f"| prec {verdicts['answer_precision']:.4f} "
                        f"| recall {verdicts['answer_recall']:.4f}"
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
                    append_judge_row(
                        judge_path,
                        _record_row(row, mode=mode, config_name=config_name,
                                    verdict=verdict or NA),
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
                    "command to resume (irrelevant rows are skipped, judged ones kept)."
                )
                return

    started = time.perf_counter()
    asyncio.run(_pass())
    record["elapsed_s"] = round(time.perf_counter() - started, 1)
    record["judge_calls"] = engine.calls
    record["judge_retries"] = engine.retries

    judge_rows = [row for row in read_csv_rows(judge_path) if row.get("financebench_id")]
    judge_summary = summarize_judge(judge_rows)
    record["judge_summary"] = judge_summary
    summary_path = results_dir / f"{config_name}_{mode}_summary.json"
    base_summary = summarize(
        read_csv_rows(base_csv),
        config_name=config_name,
        mode=mode,
        top_k=int((config.get("retrieval") or {}).get("top_k") or DEFAULT_TOP_K),
    )
    # BOTH summary surfaces render from ONE summary dict (ticket 04): the
    # canonical JSON gains the judged block, the human summary CSV re-renders
    # with the judged means and their coverage counts beside them.
    summary_csv = summary_csv_path(results_dir, config_name, mode)
    merged_summary = merge_with_summary(base_summary, judge_summary)
    reporting.write_json(summary_path, merged_summary)
    write_summary_csv(summary_csv, merged_summary)
    # the ONE summary table refreshed with judged columns — the separate judged
    # console block is dead (ticket 04)
    print(format_summary(merged_summary))
    if record["stop"]["reason"] == "daily-quota-429":
        print(
            "STOP: judge daily quota reached — judged rows so far are kept "
            "(append-only); rerun the same command to resume."
        )
    record["summary_csv"] = str(summary_csv)

    manifest_path = judge_manifest_path(results_dir, config_name, mode)
    write_manifest(
        manifest_path,
        record={
            **{k: v for k, v in record.items() if k != "judge_summary"},
            "csv": str(judge_path),
            "summary": str(summary_path),
        },
        base={
            "config": config_name,
            "mode": mode,
            "judge_model": record.get("judge_model", ""),
            "resume_key": "(financebench_id, mode)",
            "metrics": list(JUDGE_METRICS),
        },
    )
    record["csv"] = str(judge_path)
    record["summary"] = str(summary_path)
    record["manifest"] = str(manifest_path)
    return record
