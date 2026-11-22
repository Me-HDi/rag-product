# Spec: answer verdict — one three-class judged metric replaces the claim-level suite

`Status: resolved`

## Problem Statement

The operator runs evaluations against SEC-filing Questions and wants one
answer to one question per row: **was the answer right?** The judged suite
answers a different question. It returns three 0..1 scores — `faithfulness`,
`answer_precision`, `answer_recall` — and the operator has to read a
distribution to reach a verdict the operator already holds in their head.

Three costs come with it:

- **Interpretation.** A row whose answer reaches the right conclusion with the
  wrong number scores precision 0.0 and recall 0.0, the same as an answer that
  is wrong in every way. The stored Baseline records exactly this: two judged
  rows, precision mean 0.0, recall mean 0.0.
- **Spend.** One Question needs up to 8 judge calls (measured: `judge_calls:
  24` for one judged row). The free tier's window cannot carry a 74-Question
  round, so the judged suite stops at 7 sidecar rows for 11 Questions.
- **Coupling.** `faithfulness` needs the retrieved contexts. The judged pass
  therefore rebuilds a retriever, replays chunks from the embed cache, and
  cannot run without the corpus and Qdrant.

The operator wants a class, not a score: `correct`, `incorrect`, or `refusal`.
The verdict needs the Question, the gold answer, and the generated answer —
nothing else. The refusal signal already exists in the ledger as the
`insufficient` flag, so the expensive half of the current suite is buying a
distinction the deterministic pass already knows.

## Solution

Replace the three judged metrics with ONE judged metric per Question: the
**Answer Verdict**.

- The metric is a ragas `DiscreteMetric` whose allowed values are the three
  verdicts and whose inputs are the Question, the gold answer, and the stored
  answer.
- A flagged refusal (`insufficient` true) becomes `refusal` with zero judge
  calls; the judge prices only the rows that produced a real answer.
- The judged pass stops replaying contexts. It reads the ledger and the gold
  answer, writes the verdict, and needs no Qdrant, no embed cache, and no
  retriever.
- The report carries one `answer_verdict` cell instead of three judged cells
  and drops `context_replay`.
- The summary reports accuracy, refusal rate, and incorrect rate as three
  separate rates, each with the count of rows behind it. No single score is
  produced anywhere.
- The Baseline comparison rule becomes explicit: accuracy up, incorrect rate
  not up.
- The retired metric names, the claim-decomposition knobs, the replay
  machinery, and the old run artifacts are deleted.

The judge Endpoint, the ADR-0002 retry policy, the resumability key, and the
daily-quota stop behaviour are reused unchanged.

## User Stories

1. As an operator, I want one judge call per answered Question, so a free-tier
   window covers the whole Eval set instead of a handful of rows.
2. As an operator, I want a flagged refusal to become `refusal` with no judge
   call, so refusal accounting costs nothing.
3. As an operator, I want the judged pass to run without Qdrant, the embed
   cache, or a retriever, so I can judge a stored ledger on any machine.
4. As an operator, I want `--judge none|dense|hybrid|both` to keep its current
   meaning, so staged spend still works as documented.
5. As an operator, I want the daily-quota 429 to keep stopping the pass
   cleanly with resumable rows, so multi-window rounds survive.
6. As an operator, I want the judge to remain the config's own
   `eval.judge_llm` Endpoint at temperature 0 through the ADR-0002 bridge, so
   the provider-agnostic rule holds.
7. As an operator, I want the old sidecar, judge manifest, and Baseline marker
   deleted, so the results directory holds no file the code can no longer
   read.
8. As an evaluator, I want the verdict to be one of three words, so I read a
   class instead of interpreting a score.
9. As an evaluator, I want accuracy, refusal rate, and incorrect rate reported
   separately, so a refusal trend cannot hide inside one score.
10. As an evaluator, I want all three rates to use the judged rows as their
    denominator, so the three rates sum to 100% and a refusal counts against
    accuracy.
11. As an evaluator, I want the count of rows behind each rate and the `n-a`
    count beside it, so a small n cannot masquerade as a rate.
12. As an evaluator, I want a `--judge none` round to carry no rates at all,
    so an unjudged round never shows a fake refusal rate.
13. As an evaluator, I want `answer_verdict` to read `n-a` in the report until
    that row has a verdict, so the report is readable mid-staging.
14. As an evaluator, I want an answer that declines the Question to read
    `refusal`, so an abstention is visible as its own class.
15. As an evaluator, I want a caveat attached to a stated answer to stay out
    of `refusal`, so `financebench_id_01319` (gold `0`, answer "restructuring
    costs are not explicitly outlined … the quantity is 0") reads `correct`.
16. As an evaluator, I want the right conclusion with wrong numbers to read
    `incorrect`, so `financebench_id_00799` (answer improves 0.53→0.57 against
    gold 0.67→0.69) gets no credit for the direction.
17. As an evaluator, I want the 1% relative tolerance stated in the judge
    prompt, so the verdict agrees with Numeric match.
18. As an evaluator, I want Citation markers stripped before the judge reads
    the answer, so a `[n]` marker is never read as a quantity.
19. As an evaluator, I want Numeric match kept as a detail column, so a
    deterministic check sits beside the judged verdict.
20. As an evaluator, I want the summary to keep one row per Question type plus
    `overall`, so quality stays readable per type.
21. As an evaluator, I want the summary JSON to store the three verdict counts,
    the three rates, and the judged/`n-a` counts, so the distribution is
    auditable without re-reading the report.
22. As an evaluator, I want a config to beat the Baseline only when accuracy
    rises and the incorrect rate does not rise, so the comparison rule is not
    a judgement call.
23. As a maintainer, I want the glossary to hold Answer Verdict, Accuracy,
    Refusal rate, and Incorrect rate, and to drop the three retired entries, so
    code, config, and docs share one noun.
24. As a maintainer, I want ADR-0006 to supersede the judged-metric part of
    ADR-0004, so the retired suite keeps a written reason.
25. As a maintainer, I want one owner for the three verdict strings, so the
    prompt, the parser, the report, and the renderers cannot drift.
26. As a maintainer, I want the claim-decomposition knobs and the replay
    machinery deleted rather than flagged off, so no dead path ships.
27. As a maintainer, I want the README's metric tables, command reference, and
    config reference to describe the new surface, so the docs never contradict
    the code.
28. As an agent, I want every test to run offline through fakes, so the change
    proves itself with no hosted calls.

## Implementation Decisions

### The metric and its library

- **Where `DiscreteMetric` lives.** In `ragas==0.4.3` the class is at
  `ragas.metrics.DiscreteMetric` (`ragas/metrics/discrete.py:19`), NOT in
  `ragas.metrics.collections`. It is a custom-metric class, not a bundled
  benchmark metric: `ragas/metrics/__init__.py` lists it in `__all__` under
  "LLM-based metrics (moved from experimental)", and it is absent from that
  module's `_DEPRECATED_METRICS` map. That map deprecates the specific metric
  implementations (`Faithfulness`, `FactualCorrectness`, …) in favour of
  `ragas.metrics.collections`; importing `DiscreteMetric` raises no
  `DeprecationWarning` (verified under `-W error::DeprecationWarning`). The
  collections package ships no discrete metric: its nearest neighbours
  (`RubricsScoreWithoutReference`, `AspectCritic`) return a score or a binary
  pass, and mapping a rubric score back onto three classes invents a threshold
  the operator rejected. Verified constructor:
  `DiscreteMetric(name: str, allowed_values: list[str] = ..., prompt: str |
  Prompt | None = None)`.
- **`discrete_metric` (lowercase) is not used.** It is the decorator variant:
  it converts a plain Python function into a discrete metric and evaluates
  that function locally, with no judge call. The judge path needs the class,
  because the verdict must come from an LLM.
- **Construction.** `DiscreteMetric(name="answer_verdict",
  allowed_values=["correct", "incorrect", "refusal"], prompt=ANSWER_VERDICT_PROMPT)`.
  The order is the glossary order.
- **Call shape.** `ascore` is inherited from `SimpleLLMMetric` and pops `llm`
  from its kwargs:
  `result = await metric.ascore(llm=self._llm, question=..., reference=...,
  response=...)`. It calls `llm.agenerate(prompt_text, response_model=...)`,
  and the repo's `llm_factory` LLM (`InstructorBaseRagasLLM`) already has that
  exact signature, so no adapter is needed. The returned
  `MetricResult.value` is the verdict string.
- **The reason is generated and discarded.** `DiscreteMetric`'s response model
  is fixed by the library and REQUIRES two fields: `reason` (free text) and
  `value` (enum of the allowed values). The judge therefore returns a
  rationale on every call whether we ask or not. The sidecar stores only the
  verdict; persisting the reason later is a zero-cost, one-column change. The
  prompt must not ask for output shape — the library's schema owns it.
- **Value validation is ours.** `ascore` does not call
  `validate_result_value`. The engine checks `result.value in VERDICTS`; any
  other value records that row `n-a` as a judge error and the pass continues.

### Inputs, prompt, and boundary rules

- **Inputs.** `question` = the ledger's Question text; `reference` = the
  ledger's gold answer; `response` = the ledger's stored answer with
  `CITATION_MARKERS` removed. No retrieved contexts, no Question type, no
  gold pages.
- **Prompt home.** `ANSWER_VERDICT_PROMPT` is a module constant in
  `judging.py`, a plain string (the class calls `.format(**kwargs)` on it). It
  uses exactly the placeholders `{question}`, `{reference}`, `{response}`.
- **Prompt content.** Zero-shot. It states the three values, the four boundary
  rules below, and the 1% relative tolerance — the same tolerance Numeric
  match applies. It asks for the verdict only; the library supplies the
  reasoning field.
- **Boundary rules (the four settled calls).**
  1. `refusal` requires declining the Question as asked. A caveat attached to
     a stated answer is not a refusal.
  2. `correct` requires the same conclusion AND the gold's key numbers within
     1% relative. Same direction with different numbers is `incorrect`.
  3. Extra true facts do not hurt. A fact that contradicts the gold's numbers
     does.
  4. A qualitative gold (a segment name, a yes/no) needs only the conclusion.
- **Citation stripping.** `CITATION_MARKERS` MOVES from `eval.py` to
  `prompts.py`, which already owns the answer-text vocabulary
  (`INSUFFICIENCY_STATEMENT`, `is_insufficient`). `eval.py` and `judging.py`
  both import it from there — a module-level import from `judging` to `eval`
  would close an import cycle (`eval` already imports `judging`).

### Refusals

- A ledger row whose `insufficient` is `true` gets the sidecar verdict
  `refusal` with zero judge calls and no text validation.
- A row the judge calls `refusal` is an abstention phrased in the model's own
  words; both paths write the same value.
- The docstrings that promise "a refusal reads not exercised, never a zero"
  (`reporting.py`, `judging.py`) are rewritten: a refusal is now a verdict.
  Only the spend is skipped.

### Artifacts

- **Ledger CSV** — unchanged contract. `insufficient` and `numeric_match` keep
  their meaning: Numeric match still reads `n-a` on a refusal, because the
  numeric capability was not exercised.
- **Judge file** — `<config>_<mode>_judge.csv`, append-only, resumable by
  `(financebench_id, mode)`. Columns exactly:
  `financebench_id, mode, config, question, type, answer_verdict`.
  The `_judge.csv` suffix is kept, as instructed.
- **Report CSV** — `<config>_<mode>_report.csv`, derived, rewritten in place.
  Eighteen columns, exact order:
  `financebench_id, mode, config, question, type, gold_doc, gold_pages,
  gold_served_pages, retrieved_pages, filing_hit, any_gold_page_hit,
  all_gold_pages_hit, page_mrr, insufficient, answer, gold_answer,
  answer_verdict, numeric_match`.
  `JUDGED_CELLS` becomes `("answer_verdict",)`.
- **Summary CSV** — one row per Question type plus `overall`. Columns:
  `question_type, n, filing, any_pg, all_pg, page_mrr, page_mrr_ranked,
  accuracy, accuracy_judged, refusal_rate, refusal_rate_judged,
  incorrect_rate, incorrect_rate_judged`.
  Each `*_judged` column is the denominator of its rate: the count of rows in
  the group with a verdict. `n` stays the count of all rows in the group.
- **Summary JSON** — the deterministic block unchanged, plus a `judge` block
  when a judged pass ran. Per Question type and overall, one entry of the
  shape:
  `{"answer_verdict": {"correct": n, "incorrect": n, "refusal": n, "na": n},
  "accuracy": {"rate": f|null, "judged": n, "na": n}, "refusal_rate": {...},
  "incorrect_rate": {...}}`.
  `judged` equals the sum of the three verdict counts; the three rates are
  `count / judged` and are `null` when `judged` is 0. This mirrors the stored
  Numeric-match precedent (a rate, its denominator, its `n-a` count).
- **Manifest run record** — `rows_drift` is removed; `rows_insufficient` is
  renamed `rows_refusal` (rows whose verdict came from the flag, no judge
  call). `rows_text_missing`, `rows_judge_error`, `judge_error_ids`,
  `judge_error_detail`, `judge_calls`, `judge_retries`, and `stop` keep their
  meaning.
- **Baseline marker** — `metrics` holds the deterministic `overall` block
  verbatim plus the `judge.overall` block verbatim. The retired metric names
  cannot appear. A `--judge none` round records the block with all counts 0
  and every rate `null`.

### Aggregation and the Baseline rule

- **Denominators.** Accuracy = `correct / judged`. Refusal rate =
  `refusal / judged`. Incorrect rate = `incorrect / judged`. The three sum to
  1 within float tolerance whenever `judged > 0`. Refusals count against
  accuracy; the Eval set contains no unanswerable Question, so a refusal is
  always a failure.
- **`n-a`.** A row with no verdict counts in `na`, never in a numerator or a
  denominator. `--judge none` produces no `judge` block, so no rate exists.
- **Baseline comparison.** A config beats the Baseline when accuracy rises and
  the incorrect rate does not rise. Refusal carries no separate gate: because
  it counts against accuracy, a config that refuses more already pays for it.
  The Glossary's Baseline entry is rewritten to say this.

### One owner per shape

- The three verdict strings and the judged-metric tuple live in
  `eval_summary.py`, beside `JUDGED_METRICS` — the same owner the
  `JUDGE_METRICS`/`JUDGED_METRICS` collapse established. `JUDGED_METRICS`
  becomes `("answer_verdict",)`; `VERDICTS` becomes
  `("correct", "incorrect", "refusal")`. `judging.py` imports both and never
  restates a literal.

### Retire and delete

- Deleted from the code: `Faithfulness`, `FactualCorrectness`, `FACTUAL_KNOBS`,
  the factual-kwargs plumbing, `replay_class`, the fingerprint comparison, the
  judged pass's retriever and embed-cache construction, `context_replay`, and
  `DEFAULT_TOP_K`. `run_judge` loses its retriever parameter and becomes a
  CSV-in / CSV-out pass.
- Deleted from `results/eval/`, at the operator's explicit instruction, and only
  once the offline suite is green:
  - the retired judged sources: `default_dense_judge.csv`,
    `default_dense_judge_manifest.json`, `baseline.json`;
  - the derived artifacts still carrying the old contract, for both configs:
    `default_dense_report.csv`, `default_dense_summary.csv`,
    `default_dense_summary.json`, `m2-header1024_dense_report.csv`,
    `m2-header1024_dense_summary.csv`, `m2-header1024_dense_summary.json`.
  The judged sources are NOT in git (`results/` is ignored at `.gitignore:25`),
  so their seven judged rows are gone for good once deleted; no code will be
  able to reproduce a metric that no longer exists. The derived artifacts lose
  nothing: the join rebuilds them on the next run of their config.
- Kept: the ledgers (`default_dense.csv`, `m2-header1024_dense.csv`) — paid
  answering work under the append-only rule — the id file
  `sample_11_balanced.txt`, and every non-eval directory under `results/`.
- No live run is part of this change. `baseline.json` stays absent until the
  operator runs `--mark-baseline` on a completed judged pass: the summary and
  Baseline-marker formats are built and proven offline, but the first new marker
  is an operator-paced action, not a step of this work.
- Deleted from `tests/`: `tests/test_judging_engine.py` (its whole content is
  the float `MetricResult` unpacking and the faithfulness NaN gate), and the
  replay-class and faithfulness tests inside `tests/test_judging.py`.
- Docs: `README.md` metric tables, command reference, config reference (the
  `atomicity`/`coverage` rows), project layout, and measurement praxis;
  `GLOSSARY.md` (three entries out, four in, Baseline rewritten);
  `CODING_STANDARDS.md` (the precedent sentence that cites the three retired
  glossary entries); `configs/m2-header1024.yaml` (the comment naming
  faithfulness as the large-prompt case). A new
  `docs/adr/0006-answer-verdict-replaces-the-claim-level-judged-suite.md`
  supersedes the judged-metric part of ADR-0004; ADR-0004 itself is not edited
  (ADRs are history).

## Testing Decisions

- A good test asserts what a run writes, what a rerun resumes, and what a stop
  keeps — never how the judge call is arranged internally. The seam stays the
  runner's integration seam: canned answers for the deterministic pass, an
  injected fake judge returning scripted verdicts, no retriever at all.
- The fake judge mirrors the real protocol shape: it returns a
  `MetricResult`-shaped object with `value` and `reason`, so a test can assert
  that the reason is discarded and that an out-of-set value becomes a
  judge-error row.
- Cases the suite must cover: the metric construction (allowed values and
  prompt placeholders); a flagged refusal writing `refusal` with zero calls; an
  unflagged abstention writing `refusal` from the judge; a judge error and an
  out-of-set value each writing `n-a` while the pass continues; the sidecar
  contract and resume key; the report contract order, the `n-a` fill before a
  verdict exists, and the join keyed by `(financebench_id, mode)`; the three
  rates plus counts in the summary CSV and JSON, including the `judged` equals
  the verdict-count sum and the sum-to-1 invariant; a `--judge none` round
  producing no rates; the Baseline marker carrying the new block and none of
  the retired names; the daily-quota stop with a resumable remainder.
- The suite stays network-free and Qdrant-free. The replay retriever fake dies
  with the replay code; nothing replaces it, because the judged pass no longer
  touches retrieval.

## Out of Scope

- Comparing new verdicts against the retired precision/recall/faithfulness
  numbers. No translation exists between a claim-level 0..1 score and a
  three-way class; the old numbers are deleted with their artifacts.
- A second judge, an inter-judge agreement check, or a stability sample. One
  verdict per row, as decided.
- Re-judging the seven rows that exist today. They are deleted with the old
  suite and are not reproducible under the retired metric.
- A full 74-Question run under the new suite; the 11-Question balanced sample
  remains the round.
- Any change to answering, prompting, retrieval, ranking, chunking, Hit@k,
  Page MRR, Numeric match's rules, the ingest/ask CLIs, or the Reranker.
- The judge model choice and the free tier's quota. The pass gets cheaper; the
  Endpoint stays as configured.
- The `JudgeClient` `/v1` append quirk (`judging.py:315-319`) against a
  `v1beta/openai` base URL. It works today (the recorded failure is a Google
  quota 429, not a 404) and this change does not touch it.

## Further Notes

- **Cost, measured against the current artifacts.** The retired suite spent 24
  judge calls on one row (up to 8 per row in the worst case). The new suite
  spends at most 1 call per row and 0 per flagged refusal. On the 11-Question
  sample, whose ledger holds 5 flagged refusals, a complete verdict pass is at
  most 6 calls.
- **Why the judged pass gets simpler than the metric swap alone.** Deleting
  faithfulness deletes its only consumer of replayed contexts. That removes
  the retriever construction, the sha256 embed cache read, the fingerprint
  comparison, and the `exact`/`set`/`drift` vocabulary from the judged path —
  roughly a third of `judging.py` — and it is what makes the one-call budget
  real, not just the metric choice.
- **The glossary is written before the code** (CODING_STANDARDS.md, "Domain
  nouns come from the glossary"). Two terms must not blur: `insufficient` is a
  CAUSE (the answer took the insufficiency escape), `refusal` is a VERDICT
  (the answer declines). A row can only be one, and the verdict is what the
  rates count.
- **Risk.** A judge that ignores the schema still cannot return a fourth
  value: the library constrains `value` to the allowed-value enum and
  instructor re-asks on a validation failure. A value that slips through the
  facing check is caught by the engine's own validation and parked as `n-a`.
- **ragas telemetry** stays offline-silent exactly as today: the env flag is
  set before any ragas import, in `judging.py`.

## Resolution

Implemented on `feat/answer-verdict` as seven merged tickets (`6d9dfb2`, `cc38725`,
`c066c8f`, `9a2260e`, `22b0d67`, `58ae30f`, `ec1f4da`). The offline suite passes at
400 tests with ruff clean on the integration tip. The retired judged sources and the
stale old-contract derived artifacts named under "Retire and delete" are gone from
`results/eval/`; the ledgers, deterministic manifests, and id file remain. No live run
is part of the change, so `baseline.json` stays absent until the operator marks a
completed judged pass.
