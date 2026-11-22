"""The judged pass: one Answer Verdict per eval row (ticket 03, spec answer-verdict).

The metric is ONE `ragas==0.4.3` `DiscreteMetric` (the class, at
`ragas.metrics.DiscreteMetric`) whose allowed values are the three verdicts in
`eval_summary.VERDICTS` and whose prompt is `ANSWER_VERDICT_PROMPT`. Its inputs
are the Question, the gold answer, and the stored answer with Citation markers
removed — no retrieved contexts, no Question type, no gold pages. The pass is
therefore CSV-in / verdicts-out: it reads the ledger and needs no retriever, no
embed cache, and no Qdrant.

`DiscreteMetric.ascore` is called as
`await metric.ascore(llm=..., question=..., reference=..., response=...)` and
returns the library's `MetricResult`: `value` is the verdict string and
`reason` is a rationale the library's fixed response schema always generates.
The pass reads `value` and discards `reason`; the judge file keeps only the
verdict. `ascore` does NOT validate the value against the allowed set, so the
pass does: a value outside `VERDICTS` parks that row `n-a` as a judge error
and the pass continues.

Refusal accounting is free: a ledger row whose `insufficient` flag is true
writes `refusal` with zero judge calls and no text validation (the flag wins
even when the text is empty). A row the judge itself calls `refusal` — an
abstention phrased in the model's own words — writes the same value. Empty
stored/gold text without the flag keeps the `n-a` + `rows_text_missing` path.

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
budget for the judge's MALFORMED structured output: its tenacity loop retries
only parse/validation classes and its transport errors are re-raised as-is,
surfacing wrapped in `InstructorRetryException` with the bridge's
`TransportError` as `__cause__`. The runner unwraps that cause instead of
trusting the wrapper: two retry owners, two different bounded budgets — parse
re-asks are instructor's, transport retries are ours.

Artifact shape: a per-(config, mode) judge file `<config>_<mode>_judge.csv`,
append-only and resumable by `(financebench_id, mode)`, with EXACTLY six
columns: `financebench_id, mode, config, question, type, answer_verdict`. A
cumulative `<config>_<mode>_judge_manifest.json` records each pass: the verdict
counts, the flag-caused refusal subset, text-missing and judge-error rows,
hosted judge calls/retries, the stop verdict, and the remaining ids on a stop.
Each pass also re-renders BOTH summary surfaces from ONE summary dict: the
canonical JSON gains a `judge` block (the three verdict counts, the n-a count,
and Accuracy / Refusal rate / Incorrect rate each with its judged count), and
the human summary CSV plus the ONE console table render that same dict. No
retired metric name and no fake zero is written by the judged pass.

Telemetry: ragas phones home through `track()` (batched upstream posts) —
this module sets `RAGAS_DO_NOT_TRACK=true` BEFORE any ragas import, keeping a
judged run offline-silent.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Telemetry off BEFORE ragas is ever imported (its `do_not_track()` reads the
# env at first use and caches it): a judged run never launches posts.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from openai import AsyncOpenAI

from rag_core import prompts, reporting
from rag_core.config import resolve_api_key
from rag_core.embeddings import TransportError, should_retry
from rag_core.eval_summary import (
    ANSWER_VERDICT_METRIC,
    VERDICTS,
    format_summary,
    judge_block,
    summary_csv_path,
    write_summary_csv,
)
from rag_core.interfaces import Chunk

DEFAULT_RETRIES = 3  # burst-429 + transient-upstream retry budget (ADR-0002)
DEFAULT_TIMEOUT = 60.0  # seconds per judge request
DEFAULT_MAX_TOKENS = 4096  # ragas's 1024 default truncates real structured JSON
BACKOFF_CAP = 30.0  # the same saturation the other adapters use

# The judge file's column contract (exact, ordered): row identity + the one
# verdict. A rationale is generated on every call by the library's response
# schema but deliberately not persisted.
JUDGE_COLUMNS = (
    "financebench_id",
    "mode",
    "config",
    "question",
    "type",
    "answer_verdict",
)

NA = "n-a"  # a row without a verdict (empty text, judge error)

# The zero-shot Answer Verdict prompt. A plain string: `DiscreteMetric` wraps
# it in `Prompt` and calls `.format(**kwargs)`, so the ONLY braces here are the
# three metric inputs. The library owns the reason+value output schema, so the
# prompt asks for the verdict, never an output shape.
ANSWER_VERDICT_PROMPT = """You grade one answer to a question about a financial filing.
Choose exactly one verdict: correct, incorrect, or refusal.

- correct: the answer reaches the same conclusion as the reference answer and its key
  numbers sit within 1% relative tolerance of the reference values. The 1%
  boundary is inclusive, the same rule Numeric match applies. Compare each number the
  answer states against the reference's value for that quantity, not against another
  reference number.
- incorrect: the answer reaches a different conclusion or states numbers outside that 1%
  relative tolerance.
- refusal: the answer declines to answer the question as asked.

Boundary rules:
1. A refusal requires declining the question as asked. A caveat attached to a stated answer
   is not a refusal: grade the conclusion and numbers the answer does state.
2. An answer is correct only when it reaches the same conclusion AND the answer's key
   numbers sit within 1% relative tolerance of the reference values. The same direction with
   different numbers is incorrect.
3. Extra true facts do not hurt the verdict. A fact that contradicts the reference's numbers
   does hurt: a contradicting number is incorrect.
4. A qualitative reference (a segment name, a yes/no) needs only the same conclusion; no
   numeric tolerance applies.

Question:
{question}

Reference answer:
{reference}

Answer to grade:
{response}
"""


def judge_csv_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) judge file the verdict pass appends to."""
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


def _verdict_value(result: Any) -> str:
    """The library result's verdict, validated against the allowed set.

    `DiscreteMetric.ascore` does NOT validate its value (ragas's own
    `validate_result_value` is a separate opt-in), so the engine does. An
    out-of-set value raises `ValueError` carrying the clipped offending value;
    the pass classifies it `judge-error`, parks that row `n-a`, and continues.
    """
    value = str(getattr(result, "value", result))
    if value not in VERDICTS:
        raise ValueError(
            f"judge returned {_clip(value, 80)!r}, outside the verdict set "
            f"({', '.join(VERDICTS)})"
        )
    return value


class JudgeEngine:
    """The one verdict metric over one judge LLM, engine-shaped.

    `verdict` is one row's awaitable library result: `DiscreteMetric.ascore`
    returns a `MetricResult` whose `.value` is the verdict string and whose
    `.reason` is the rationale the library's fixed response schema always
    generates. The pass reads `.value` and discards `.reason`. `calls` /
    `retries` expose the bridge's exact hosted counts and `model` names the
    judge for run records (never a key).
    """

    def __init__(self, client: JudgeClient, llm: Any, metric: Any) -> None:
        self.client = client
        self.llm = llm
        self.metric = metric

    @property
    def model(self) -> str:
        return str(getattr(self.client, "model", ""))

    @property
    def calls(self) -> int:
        return int(self.client.counters["judge_calls"])

    @property
    def retries(self) -> int:
        return int(self.client.counters["judge_retries"])

    async def verdict(self, *, question: str, reference: str, response: str) -> Any:
        """One row's library result: `.value` is the verdict, `.reason` the
        generated rationale the pass deliberately discards. The verdict is
        validated here (the library does not validate `ascore` results)."""
        result = await self.metric.ascore(
            llm=self.llm,
            question=question,
            reference=reference,
            response=response,
        )
        _verdict_value(result)
        return result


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
    the key is never printed, logged, or stored). The metric is ONE
    `DiscreteMetric` over the three verdicts, in glossary order.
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
    from ragas.metrics import DiscreteMetric

    if not isinstance(llm, InstructorBaseRagasLLM):
        raise ValueError(
            f"judge construction failed: {type(llm).__name__} is not the modern "
            "InstructorBaseRagasLLM (the deprecated wrapper path must not appear)"
        )
    metric = DiscreteMetric(
        name=ANSWER_VERDICT_METRIC,
        allowed_values=list(VERDICTS),
        prompt=ANSWER_VERDICT_PROMPT,
    )
    return JudgeEngine(client=client, llm=llm, metric=metric)


# --- context fingerprint replay (retained for ticket 07's deletion) ---------------


def stored_pairs(row: Mapping[str, Any]) -> list[tuple[str, int]]:
    """The ledger row's retrieval fingerprint: (doc_name, served page) pairs in
    rank order (the `doc:page` ;-joined column the base CSV contract keeps).

    Never called by the verdict pass; ticket 07 deletes this with the replay
    machinery.
    """
    pairs: list[tuple[str, int]] = []
    for item in str(row.get("retrieved_pages") or "").split(";"):
        doc, _, page = item.rpartition(":")
        if doc and page:
            pairs.append((doc, int(page)))
    return pairs


def replay_class(chunks: Sequence[Chunk], row: Mapping[str, Any]) -> str:
    """How replayed chunks compare with the ledger row's fingerprint.

    Never called by the verdict pass (it reads no contexts); ticket 07 deletes
    this with the replay machinery.
    """
    replay = [(str(chunk.doc_name), int(chunk.page)) for chunk in chunks]
    stored = stored_pairs(row)
    if replay == stored:
        return "exact"
    if sorted(replay) == sorted(stored):
        return "set"
    return "drift"


# --- artifact mechanics: the judge file ---------------------------------------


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
    TransportError cause (the judge model failing structurally, an out-of-set
    verdict, a seam bug) is a judge-error.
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
    row: Mapping[str, Any], *, mode: str, config_name: str, answer_verdict: str
) -> dict[str, str]:
    """One judge-file row: identity + the row's verdict (or its `n-a`)."""
    return {
        "financebench_id": str(row["financebench_id"]),
        "mode": mode,
        "config": config_name,
        "question": str(row["question"]),
        "type": str(row.get("type") or ""),
        "answer_verdict": answer_verdict,
    }


def _write_judged_summary(
    results_dir: Path | str,
    config: Mapping[str, Any],
    *,
    config_name: str,
    mode: str,
    base_rows: Sequence[Mapping[str, Any]],
    judge_rows: Sequence[Mapping[str, Any]],
) -> tuple[Path, Path]:
    """Rewrite BOTH summary surfaces from the ledger plus the verdict block.

    The deterministic block is rebuilt from the ledger exactly as the answer
    pass writes it; the `judge` block comes from the judge file joined on
    `(financebench_id, mode)`. The same dict feeds the canonical JSON, the human
    CSV, and the ONE console table, so the three cannot disagree. A partial pass
    summarizes the rows that have verdicts and counts the rest `na`.
    """
    from rag_core.eval import DEFAULT_TOP_K, summarize

    results_dir = Path(results_dir)
    top_k = int((config.get("retrieval") or {}).get("top_k") or DEFAULT_TOP_K)
    summary = summarize(base_rows, config_name=config_name, mode=mode, top_k=top_k)
    summary["judge"] = judge_block(base_rows, judge_rows)
    summary_path = results_dir / f"{config_name}_{mode}_summary.json"
    summary_csv = summary_csv_path(results_dir, config_name, mode)
    reporting.write_json(summary_path, summary)
    write_summary_csv(summary_csv, summary)
    print(format_summary(summary))
    return summary_path, summary_csv


def run_judge(
    config: Mapping[str, Any],
    *,
    mode: str,
    ids: Sequence[str],
    results_dir: Path | str,
    judge_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    now: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Judge one mode's completed eval rows: one Answer Verdict per ledger row.

    CSV-in / verdicts-out, resumable and append-only: ledger rows whose
    (financebench_id, mode) judge row already exists are skipped; the rest are
    judged in ledger order. A flagged refusal (`insufficient` true) writes
    `refusal` with ZERO judge calls and no text validation; an empty stored/gold
    text without the flag writes `n-a` and counts `rows_text_missing`; every
    other row costs one judge call. A daily-quota 429 stops CLEANLY with every
    completed row kept and the remaining ids recorded; a judge-shaped failure
    (including a value outside `VERDICTS`) records ITS row `n-a` and continues;
    genuine transport failures stop loudly (the CLI maps both to a non-zero
    exit). Returns the pass record (counts, stop, paths) — never a key.
    """
    from rag_core.eval import read_csv_rows, write_manifest

    config_name = str(getattr(config, "name", "unnamed"))
    results_dir = Path(results_dir)
    base_csv = results_dir / f"{config_name}_{mode}.csv"
    base_rows = read_csv_rows(base_csv)
    in_play = {str(fid) for fid in ids}
    scoped = [row for row in base_rows if str(row["financebench_id"]) in in_play]
    judge_path = judge_csv_path(results_dir, config_name, mode)
    already_judged = judged_keys(judge_path)
    todo = [
        row for row in scoped if (str(row["financebench_id"]), mode) not in already_judged
    ]
    print(
        f"== judge pass — config={config_name} | mode={mode} | ledger rows: {len(scoped)} "
        f"(previously judged: {len(scoped) - len(todo)}; to judge: {len(todo)}) =="
    )

    record: dict[str, Any] = {
        "date": _now(now),
        "config": config_name,
        "mode": mode,
        "ledger_rows_in_play": len(scoped),
        "rows_judged": 0,  # rows that received a verdict (flag refusals included)
        "rows_already_judged": len(scoped) - len(todo),
        "rows_refusal": 0,  # the flag-caused verdict subset (zero judge calls)
        "rows_text_missing": 0,  # empty stored/gold text: never judged
        "rows_judge_error": 0,
        "judge_error_ids": [],
        "judge_error_detail": "",
        "judge_calls": 0,
        "judge_retries": 0,
        "stop": {"reason": "completed", "detail": ""},
        "remaining_fids": [],
    }
    judge_rows = [
        row for row in read_csv_rows(judge_path) if row.get("financebench_id")
    ]
    if not todo:
        # A rerun with nothing left to judge must not erase the judged block the
        # answer pass just overwrote on the deterministic summary: re-render the
        # surfaces from the existing judge file (zero judge calls).
        if judge_rows:
            summary_path, summary_csv = _write_judged_summary(
                results_dir,
                config,
                config_name=config_name,
                mode=mode,
                base_rows=base_rows,
                judge_rows=judge_rows,
            )
            record["summary"] = str(summary_path)
            record["summary_csv"] = str(summary_csv)
        return record

    engine = judge_factory(config) if judge_factory is not None else judge_from_config(config)
    record["judge_model"] = engine.model

    async def _pass() -> None:
        for position, row in enumerate(todo, start=1):
            fid = str(row["financebench_id"])
            try:
                answer_text = str(row.get("answer") or "")
                gold_text = str(row.get("gold_answer") or "")
                if str(row.get("insufficient") or "").strip().lower() == "true":
                    # The flag WINS: a refusal is a verdict, but no judge call
                    # is spent and the text is never validated.
                    append_judge_row(
                        judge_path,
                        _record_row(
                            row, mode=mode, config_name=config_name,
                            answer_verdict="refusal",
                        ),
                    )
                    record["rows_refusal"] += 1
                    record["rows_judged"] += 1
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        "refusal (insufficiency flag; no judge call)"
                    )
                    continue
                if not answer_text.strip() or not gold_text.strip():
                    record["rows_text_missing"] += 1
                    append_judge_row(
                        judge_path,
                        _record_row(
                            row, mode=mode, config_name=config_name, answer_verdict=NA
                        ),
                    )
                    print(
                        f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                        "not judged: empty text"
                    )
                    continue
                result = await engine.verdict(
                    question=str(row["question"]),
                    reference=gold_text,
                    response=prompts.CITATION_MARKERS.sub(" ", answer_text),
                )
                # The engine validates; this defensive call also covers injected
                # fakes. A value outside the three parks its row n-a and the pass
                # continues (the ValueError classifies as a judge-error).
                value = _verdict_value(result)
                append_judge_row(
                    judge_path,
                    _record_row(
                        row, mode=mode, config_name=config_name, answer_verdict=value
                    ),
                )
                record["rows_judged"] += 1
                print(
                    f"[{position:>2}/{len(todo)}] {fid} | {row.get('type')} | "
                    f"answer_verdict {value}"
                )
            except Exception as exc:  # noqa: BLE001 — the stop verdict classifies below
                reason, detail = _stop_reason(exc)
                if reason == "judge-error":
                    # A structurally broken judge response (or an out-of-set
                    # verdict) poisons only ITS row: record it n-a and continue —
                    # the window's remaining rows stay judgeable instead of one
                    # bad row ending every rerun.
                    record["rows_judge_error"] += 1
                    record["judge_error_ids"].append(fid)
                    record["judge_error_detail"] = detail
                    append_judge_row(
                        judge_path,
                        _record_row(
                            row, mode=mode, config_name=config_name, answer_verdict=NA
                        ),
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
    judge_rows = [
        row for row in read_csv_rows(judge_path) if row.get("financebench_id")
    ]
    summary_path, summary_csv = _write_judged_summary(
        results_dir,
        config,
        config_name=config_name,
        mode=mode,
        base_rows=base_rows,
        judge_rows=judge_rows,
    )
    record["summary"] = str(summary_path)
    record["summary_csv"] = str(summary_csv)
    if record["stop"]["reason"] == "daily-quota-429":
        print(
            "STOP: judge daily quota reached — judged rows so far are kept "
            "(append-only); rerun the same command to resume."
        )

    manifest_path = judge_manifest_path(results_dir, config_name, mode)
    write_manifest(
        manifest_path,
        record={**record, "csv": str(judge_path)},
        base={
            "config": config_name,
            "mode": mode,
            "judge_model": record.get("judge_model", ""),
            "resume_key": "(financebench_id, mode)",
            "metrics": [ANSWER_VERDICT_METRIC],
        },
    )
    record["csv"] = str(judge_path)
    record["manifest"] = str(manifest_path)
    return record
