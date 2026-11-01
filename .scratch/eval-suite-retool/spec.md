# Spec: eval suite retool — one report, judged answer metrics, per-type summary CSV

`Status: ready-for-agent`

## Problem Statement

The operator runs evaluations against SEC-filing questions and wants one quality
picture per question. Today the eval command produces a deterministic
retrieval CSV plus, behind an optional `--ragas` flag, a sidecar of three
judged metrics: the two judged retrieval metrics (`context_recall`,
`context_precision`) duplicate what the deterministic retrieval metrics already
measure, they cost judge calls every round, and they never land in the
per-question surface — their numbers live in a separate sidecar merged only
into the JSON summary. There is no single final report carrying the metrics
that matter, the human summary is JSON-only, and the stored baseline predates
the metric suite the operator actually wants: deterministic retrieval metrics,
factual correctness of the answer (recall and precision), and faithfulness.

## Solution

Retool the eval command into one resumable pipeline that, per eval round:

- answers each Question through the existing pipeline exactly as today
  (deterministic retrieval metrics unchanged),
- then automatically judges every answered row (both modes by default) for
  `faithfulness`, `answer_precision`, and `answer_recall` through the judge
  LLM,
- writes ONE final per-question report CSV per (config, mode) joining
  deterministic metrics, judged metrics, and helpful details,
- writes a human summary CSV carrying overall and per-question-type
  aggregations of ONLY these metrics, with coverage counts beside every mean
  (the JSON summary stays canonical alongside it),
- retires the judged retrieval metrics, demotes `numeric_match` to a report
  detail, deletes the old artifacts, and marks the first completed run of the
  11-question balanced sample (dense mode) as the new official baseline.

Judged calls stay resumable by `(financebench_id, mode)` and stage cleanly
across daily quota windows; the judge's own endpoint block, retry policy, and
call-count telemetry are reused unchanged.

## User Stories

1. As an operator, I want the eval command to run the judged pass
   automatically after each mode's answer pass, so that I get judged metrics
   without remembering a second invocation.
2. As an operator, I want judged coverage symmetric across modes (the same
   judgment suite and report shape for dense and hybrid), so that mode
   comparisons are apples-to-apples.
3. As an operator, I want a `--judge none` opt-out, so that a round can run
   deterministic-only when I don't want judge spend.
4. As an operator, I want `--judge dense` / `--judge hybrid` narrowing, so I
   can direct judge spend at one mode on a small quota day.
5. As an operator, I want the judged pass resumable per
   `(financebench_id, mode)`, so staged multi-window rounds never re-bill a
   judged row.
6. As an operator, I want a daily-quota 429 during judging to stop the pass
   cleanly keeping every completed judged row, print the resume state, and
   exit zero, so the staged round survives the free tier's windows.
7. As an operator, I want other transport failures during judging to stop
   loudly with a non-zero exit, so I notice real provider breakage instead of
   silent gaps.
8. As an operator, I want the exact judge-call and judge-retry counts in the
   run manifest, so window pacing rests on measured facts.
9. As an operator, I want the old judged retrieval metrics
   (`context_recall`, `context_precision`) to stop being computed, so judged
   calls buy answer quality instead of duplicating deterministic retrieval
   numbers.
10. As an operator, I want the old run artifacts deleted (ledgers, summaries,
    manifests, judge sidecars, baseline marker, console logs) with the id
    files kept, so the results directory reflects only the new suite while
    git history preserves the old numbers.
11. As an operator, I want the first completed run of the 11-question balanced
    sample (dense mode) marked as the new baseline, so the bar the next
    config must beat exists under the new metric names.
12. As an operator, I want `baseline.json` backfilled only on my explicit
    decision, so a partial round never silently becomes THE baseline.
13. As an evaluator, I want one final report CSV per (config, mode) with the
    deterministic metrics, the three judged metrics, and the helpful details,
    so analysis needs a single file.
14. As an evaluator, I want the report join keyed by
    `(financebench_id, mode)` and idempotent per run, so reruns rewrite the
    derived report rather than growing stale duplicate rows.
15. As an evaluator, I want judged cells to read n-a in the report until that
    row's judgment exists, so the report is readable mid-staging.
16. As an evaluator, I want `answer_precision` and `answer_recall` computed
    from the stored answer against the gold answer directly, so replay drift
    never blocks answer-quality measurement.
17. As an evaluator, I want faithfulness gated by the offline context replay
    (exact/set valid, drift → n-a), so I never judge faithfulness against
    stale text.
18. As an evaluator, I want insufficiency-escape rows to carry n-a judged
    metrics, so a refusal is recorded as "not exercised", never as a zero.
19. As an evaluator, I want every judged aggregate to report its coverage
    count next to the mean, so small-n types cannot masquerade as rates.
20. As an evaluator, I want per-question-type aggregations (overall +
    `domain-relevant` / `metrics-generated` / `novel-generated`) in the
    summary, so mode quality is read per type per spec user story 25's
    original intent.
21. As an evaluator, I want the summary CSV as the human artifact and the
    JSON as the canonical machine artifact, so both surfaces stay consistent
    from one summary dict.
22. As an evaluator, I want `numeric_match` kept as a detail column with its
    n-a count preserved in the JSON summary, so determinism's honesty stays a
    click away without crowding the judged suite.
23. As an evaluator, I want the console to print ONE summary table whose
    column set matches the summary CSV, so a staged window's reading needs no
    side block.
24. As an operator, I want the judged pass to replay contexts offline at zero
    hosted cost, so faithfulness judging adds judge calls but not embed
    calls.
25. As an operator, I want claim-decomposition granularity knobs
    (`atomicity`, `coverage`) configurable and defaulted to the library's
    defaults, so call spend can be tuned per config without code changes.
26. As an operator, I want the judge to remain the config's own
    `eval.judge_llm` endpoint with temperature pinned to 0, so judged scores
    follow ADR-0001's provider-agnostic endpoint rule and stay
    deterministic.
27. As an operator, I want ragas telemetry disabled before any judged import,
    so judged runs stay offline-silent.
28. As an operator, I want the deterministic retrieval metrics, numeric-match
    rules, page-offset wiring, and ids-file selection untouched, so prior
    verdicts and the resume machinery keep their meaning.
29. As a maintainer, I want the `--ragas` flag removed from the CLI surface,
    so no dead path ships beside its replacement.
30. As a maintainer, I want glossary entries for Faithfulness, Answer
    Precision, and Answer Recall, so the repo speaks the new suite's language
    unambiguously.
31. As a maintainer, I want an ADR recording the judged-suite replacement and
    the quota-window staging reality, so a future reader understands why the
    judged retrieval metrics died and why rounds stage across days.
32. As a maintainer, I want the README's command reference, config reference,
    and measurement praxis updated to the new suite, so the documented
    surface never contradicts the code.
33. As a maintainer, I want the two retired judge metrics' columns to
    disappear from every new artifact, so no reader mistakes stale columns
    for supported metrics.
34. As an agent, I want tests to run fully offline through fakes, so the
    whole retooling proves itself with no hosted calls.

## Implementation Decisions

- **Metric suite (the "only the following" contract).** Deterministic
  retrieval metrics unchanged: `filing_hit`, `any_gold_page_hit`,
  `all_gold_pages_hit`, `page_mrr`. Judged answer metrics: `faithfulness`,
  `answer_precision`, `answer_recall`. `numeric_match` becomes a detail
  column (verdict true/false/n-a as computed today; no scoring change).
- **Library choice.** The judged metrics come from the collections API the
  repo already uses (`ragas==0.4.3`): `Faithfulness` (existing) and
  `FactualCorrectness` instantiated twice — `mode="precision"` for
  `answer_precision`, `mode="recall"` for `answer_recall` — over
  `response` = stored answer, `reference` = gold answer. Claim decomposition
  sticks to the library defaults; `atomicity` / `coverage` become optional
  keys on the judge config block without default-raising (call-spend
  honesty).
- **Replay gating, per metric.** The judged runner's offline context replay
  (fingerprint comparison class exact/set/drift) gates ONLY
  `faithfulness`. `answer_precision` / `answer_recall` need no contexts: a
  drift row still gets them judged from the stored texts; only faithfulness
  reads n-a there. Insufficiency-escape rows and rows whose expected texts
  are empty read n-a across the judged metrics (coverage-counted, never
  scored as zero).
- **Judge wiring unchanged in kind.** The judge is built only from the
  config's `eval.judge_llm` block through the existing bridge (own endpoint,
  temperature pinned 0, ADR-0002 retries with the single shared policy, no
  key material ever recorded). Each judged row's sidecar append and the
  pass's resumability key stay `(financebench_id, mode)`.
- **n-a cells.** Any judged cell without a finite 0..1 value reads `n-a`
  (no statements from the judge, insufficient answer, drift-gated, judge
  error row). Judge-shaped structural failures (e.g. the empty-content
  body) keep recording the row n-a and continuing the pass; only transport
  failures and the daily-quota 429 stop it.
- **CLI.** `run` gains `--judge none|dense|hybrid|both` (default `both`)
  replacing `--ragas`. With default settings the pass order per mode is:
  answer rows first (append-only ledger), then that mode's judged pass
  (append-only sidecar), then the derived report + summary are rewritten
  fresh. `--mode` and `--judge` stay orthogonal: `--mode hybrid --judge
  both` answers and judges hybrid only; `--mode both --judge none` answers
  both modes and judges none.
- **Artifacts per (config, mode):**
  - Ledger CSV (append-only, existing base contract kept as the source of
    truth for deterministic + answer columns).
  - Judge sidecar CSV `<config>_<mode>_judge.csv` (renamed from the ragas
    sidecar); columns: `financebench_id, mode, config, question, type,
    faithfulness, answer_precision, answer_recall, context_replay`.
  - REPORT CSV `<config>_<mode>_report.csv` (NEW, derived — rewritten each
    run, never the source of truth); joined on `(financebench_id, mode)`;
    contract order: `financebench_id, mode, config, question, type,
    gold_doc, gold_pages, gold_served_pages, retrieved_pages, filing_hit,
    any_gold_page_hit, all_gold_pages_hit, page_mrr, insufficient, answer,
    gold_answer, answer_precision, answer_recall, faithfulness,
    numeric_match, context_replay` (`retrieved_docs` deliberately dropped —
    doc names ride inside `retrieved_pages`' `doc:page` pairs).
  - SUMMARY CSV `<config>_<mode>_summary.csv` (NEW): one row per group —
    the three Question types plus `overall` — with columns `n`, `filing`,
    `any_pg`, `all_pg`, `page_mrr`, `answer_precision`, `answer_recall`,
    `faithfulness` each followed by its coverage-count column (`*_ranked`).
    Judged aggregates default to values from whatever rows are judged so
    far in THAT group's rows, latest state of the ledger.
  - SUMMARY JSON stays the canonical machine artifact: the deterministic
    block as today, plus the judged means with `ranked`/`na` coverage
    counts per Question type and overall, `numeric_na` preserved, and no
    ragas block.
- **Stop/exit mapping.** A daily-quota 429 mid-judging keeps rows and exits
  0 with a resume note; an exhausted transient budget or unexpected judge
  failure exits non-zero. The base answer pass mapping is untouched.
- **Retire + delete.** The judged `context_recall` / `context_precision`
  metrics and the `--ragas` flag are removed. All previous run artifacts are
  deleted from the results directory (old-format ledgers included — they
  cannot resume into the new suite anyway); the four committed id files
  (`sample_day1`, `sample_11_balanced`, `ragas_subset`, `ragas_smoke`)
  stay. Git history keeps every deleted number.
- **Baseline.** `baseline.json` is re-marked only by the operator's explicit
  `--mark-baseline` on a completed run; the agreed anchor is the 11-question
  balanced sample's dense run under the new suite, with hybrid as
  comparison. Until then the old baseline's absence is deliberate.
- **Docs.** One ADR files the judged-suite replacement (answer-level judged
  metrics replace judged retrieval metrics; judged calls satisfying both
  modes stage across daily quota windows; resumability makes that honest).
  The glossary gains Faithfulness, Answer Precision, Answer Recall;
  Numeric match's entry notes its detail-column role. README sections
  (command reference, config reference, measurement praxis) follow the new
  surface.

## Testing Decisions

- A good test here asserts external behavior only: what a run writes, what a
  rerun resumes, what a stop keeps — never how the judge calls are arranged
  internally. The seam is the runner's integration seam: one call exercises
  the full pipeline with a canned-answer fake for the deterministic pass, an
  injected fake judge returning verdictable canned metric values, and an
  injected fake retriever steering the replay classes. Pure-function
  assertions sit directly on the join (contract order, n-a filling, judged
  coverage of drift rows) and on the two summary renderers (CSV row-per-type
  shape, JSON block shape, coverage counts).
- Modules tested through that seam: the judged pass into its renamed
  sidecar (resume by `(financebench_id, mode)`, already-judged rows
  skipped, drift/insufficient/judge-error rows recorded n-a and the pass
  continuing), the report join (n-a before judgment, judged values after,
  rewritten in place), summary CSV/JSON (per-type + overall groups with
  paired coverage counts, numeric count preserved), the baseline marker
  (written only on the flag; points at the new artifacts with the new
  metric names), stop/resume (daily-quota → exit 0 + remaining ids;
  transport-error → non-zero), CLI flag mapping (`--judge` replacing
  `--ragas`; defaults; orthogonality with `--mode`).
- Prior art inside the repo: the runner-seam tests around `run_eval` with
  canned answers and the judged-pass tests with a fake judge + replay
  retriever already cover resume semantics, replay classes, quota stops,
  manifests, and CLI exit mapping — the new tests extend those files rather
  than inventing new machinery.

## Out of Scope

- Ingesting new Filings to widen the `metrics-generated` type: the type
  stays at 3 Questions in the 74-Question eval set; its aggregates carry the
  coverage counts honestly. The next round runs on the existing 11-question
  balanced sample (`sample_11_balanced.txt`), which was shaped exactly
  because of that scarcity.
- A full 74-Question re-run under the new suite: deliberately staged as
  later, operator-paced work (≈ 150 answering + several hundred judged
  calls across free-tier windows). The baseline rests on the sample round.
- Any change to answering, prompting, retrieval, raking, chunk evidence
  metrics, numeric-match picking, the ingest/ask CLIs, or the Reranker.
- The judged metrics' quality: the judge endpoint (free-tier model) and its
  known fit readings are documented concerns, not something this ticket
  tunes.
- Comparing against the committed old numbers as a live baseline: they are
  history; the new baseline marker replaces them in role only after the
  sample run.

## Further Notes

- Budget honesty for the immediate round: the 11-Question sample × both
  modes ≈ 22 answering calls plus ≈ 8 judged calls/row/mode ⇒ ~200 hosted
  calls across ~4 daily windows, resumable at every step, exact counts in
  the manifests.
- The report is the committed human surface; the ledgers and sidecar stay
  the append-only sources of truth. Deleting the old artifacts is a
  one-time commit in this ticket; after it the results directory holds only
  id files until the first new-suite run.
- Ragas telemetry is kept offline-silent exactly as today (env set before
  any judged import).
