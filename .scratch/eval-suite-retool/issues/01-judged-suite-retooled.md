# 01: Judged suite retool — answer-level judged metrics

**What to build:** The judged pass computes ONLY the answer-level judged suite: `faithfulness` (unchanged ragas metric, context-replay gated), `answer_precision` and `answer_recall` (the ragas `FactualCorrectness` metric instantiated once per mode — precision, recall — judging the stored answer against the gold answer WITHOUT contexts, so replay drift never blocks them). The judged sidecar is renamed to the judge sidecar with the new column contract; the judged retrieval metrics (`context_recall`, `context_precision`) stop being computed; claim-decomposition granularity knobs arrive on the judge config block with library defaults; resume, daily-quota, transport, and judge-error semantics are preserved exactly. Spec: `.scratch/eval-suite-retool/spec.md` (Implementation Decisions). The runner seam keeps its current parameter name until ticket 02 renames it.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] Judge sidecar CSV per (config, mode) renamed from the ragas sidecar, columns exactly `financebench_id, mode, config, question, type, faithfulness, answer_precision, answer_recall, context_replay`; judging resumes by `(financebench_id, mode)` (already-judged rows skipped, rerun completes the rest, never rewritten).
- [ ] `answer_precision` / `answer_recall` judged from the ledger row's stored answer and gold answer text directly: a `drift` replay row still gets both scored; only its `faithfulness` reads n-a.
- [ ] Faithfulness judged over replayed contexts: `exact`/`set` replay classes valid (set = rank-blind blob), `drift` → `n-a` faithfulness with the whole replay never re-judged.
- [ ] Judge config block accepts `atomicity` / `coverage` keys (library defaults when unset), plumbed to the FactualCorrectness instances; temperature stays pinned 0; telemetry stays offline-silent.
- [ ] `n-a` cells where no finite 0..1 verdict exists (insufficiency escape, empty texts, NaN metrics); a judge-shaped structural failure records ITS row `n-a` and continues the pass; a daily-quota 429 stops cleanly keeping rows with remaining ids recorded; an exhausted transport budget stops loudly.
- [ ] Pass record carries exact judge-call and judge-retry counts (never key material); the old three-metric contract and the `--ragas`-era metric set are gone from new artifacts.
