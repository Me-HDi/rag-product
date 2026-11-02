# Answer-level judged metrics replace the judged retrieval metrics

The judged retrieval metrics `context_recall` and `context_precision` duplicate what
the deterministic page/filing metrics already measure, burn judge calls on every
round, and only ever lived in a sidecar that never reached the per-question
surface. They are retired. In their place the eval pass judges the answer only:
`faithfulness`, `answer_precision`, and `answer_recall`. The judged calls for both
modes stage across the free tier's daily quota windows — resumability by
`(financebench_id, mode)` makes that staging honest instead of wasteful. `--judge`
defaults to `both`; the deterministic-only `none` and single-mode `dense` /
`hybrid` positions let a single small quota day still buy progress.

## Status

accepted

## Considered Options

- **Keep `context_recall` / `context_precision`.** They would keep being computed and
  merged into the JSON summary only, while duplicating deterministic retrieval
  numbers; rejected — judged calls buy no new information.
- **Dense-only by default.** Half the daily budget for the metric that matters;
  the baseline is read as dense vs. hybrid side by side, so judged spend must be
  symmetric, defaulting to `both`; rejected.
- **Drop judging entirely.** Keeps the round cheap, but answer quality is the
  thing being tuned and deterministic metrics cannot see it; rejected —
  `--judge none` lands the deterministic-only round instead.
- **Chosen: answer-level judged metric suite, default `both` with `none`/mode
  narrowing as the opt-back.** `Faithfulness` (ragas `Faithfulness`) gated on the
  offline context replay — `exact`/`set` valid, `drift` → n-a, no faithfulness
  judged against stale text; `answer_precision` and `answer_recall` are ragas
  `FactualCorrectness` (`mode="precision"` and `mode="recall"`) over `response` =
  the stored answer and `reference` = the gold answer, so replay drift never
  blocks them; `atomicity` / `coverage` (low/high, library default `low` on
  both) are optional `eval.judge_llm` keys. Faithful-escape rows and rows with
  empty expected text read n-a across the judged cells, never a zero.
- **One judged pass for all rows, staged across days.** Rows resume by
  `(financebench_id, mode)`; a daily-quota 429 stops cleanly keeping completed
  rows with a resume note, and other transport failures stop loudly — the same
  honesty rules the deterministic pass already follows.

## Consequences

- The retrieved suite's retire-into-history numbers live only in git history from
  the commits before this change; no old metric name, retired column, or
  `--ragas` flag ships in the new artifacts, which carry one report per
  (config, mode) with the three judged metrics.
- Comparisons between old and new results are read as history, not as a baseline
  to beat: `baseline.json` gets no marker at all until the operator runs
  `--mark-baseline` on a completed 11-question balanced sample round in dense
  mode — a partial or none round must never silently become THE baseline.
- Twice one judged suite runs per full round per mode (~8 judge calls per row per
  mode at the default decomposition), and both modes are judged so the dense /
  hybrid comparison stays apples-to-apples; `--judge none|dense|hybrid` lets a bad
  quota day still make progress.
- Faithfulness cost is paid as judge calls, not embedding calls: contexts are
  replayed offline from the stored rows at zero hosted cost.
- The judge remains the config's own `eval.judge_llm` endpoint with temperature
  pinned to 0 and the single shared ADR-0002 retry policy, so judged scores
  stay provider-agnostic and deterministic, and ragas telemetry is kept
  offline-silent before any judged import.
