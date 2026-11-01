# 01: Judged suite retool — answer-level judged metrics

**What to build:** The judged pass computes ONLY the answer-level judged suite: `faithfulness` (unchanged ragas metric, context-replay gated), `answer_precision` and `answer_recall` (the ragas `FactualCorrectness` metric instantiated once per mode — precision, recall — judging the stored answer against the gold answer WITHOUT contexts, so replay drift never blocks them). The judged sidecar is renamed to the judge sidecar with the new column contract; the judged retrieval metrics (`context_recall`, `context_precision`) stop being computed; claim-decomposition granularity knobs arrive on the judge config block with library defaults; resume, daily-quota, transport, and judge-error semantics are preserved exactly. Spec: `.scratch/eval-suite-retool/spec.md` (Implementation Decisions). The runner seam keeps its current parameter name until ticket 02 renames it.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [x] Judge sidecar CSV per (config, mode) renamed from the ragas sidecar, columns exactly `financebench_id, mode, config, question, type, faithfulness, answer_precision, answer_recall, context_replay`; judging resumes by `(financebench_id, mode)` (already-judged rows skipped, rerun completes the rest, never rewritten).
- [x] `answer_precision` / `answer_recall` judged from the ledger row's stored answer and gold answer text directly: a `drift` replay row still gets both scored; only its `faithfulness` reads n-a.
- [x] Faithfulness judged over replayed contexts: `exact`/`set` replay classes valid (set = rank-blind blob), `drift` → `n-a` faithfulness with the whole replay never re-judged.
- [x] Judge config block accepts `atomicity` / `coverage` keys (library defaults when unset), plumbed to the FactualCorrectness instances; temperature stays pinned 0; telemetry stays offline-silent.
- [x] `n-a` cells where no finite 0..1 verdict exists (insufficiency escape, empty texts, NaN metrics); a judge-shaped structural failure records ITS row `n-a` and continues the pass; a daily-quota 429 stops cleanly keeping rows with remaining ids recorded; an exhausted transport budget stops loudly.
- [x] Pass record carries exact judge-call and judge-retry counts (never key material); the old three-metric contract and the `--ragas`-era metric set are gone from new artifacts.

## Comments

### 01 Nov 2026 — implemented on `feat/retool-01-judged-suite` (agent worktree `retool-01`)

Built test-first (TDD: 21 judged-suite tests red first, then the module rewent green). Where each behavior lives:

- `src/rag_core/judging.py`: `run_judge` (pass), `JudgeEngine.score` (engine: precision/recall contexts-free, faithfulness gated), `_factual_kwargs` + `judge_from_config` (knobs plumb), `JUDGE_COLUMNS`/`JUDGE_METRICS` (contract), `_judge_means`/`summarize_judge`/`merge_with_summary`/`format_judge_summary` (judged summary block), `_stop_reason` (stop verdicts). `rag_core/eval.py` only re-points the call at `run_judge` and updates the `ragas=True` docstring — seam param shape untouched (ticket 02).
- Tests: `tests/test_judging.py` rewritten to the new contract (55 tests). Suite 357 → 364 passed, `ruff check` clean, all offline.

Notes for the reviewer:
- The judged manifest renames to `<config>_<mode>_judge_manifest.json` alongside the sidecar (the spec names the CSV; the judged pass's artifact family moves to judge naming with it).
- The judged block in the summary JSON rekeys `ragas` → `judge` ("no ragas block" in the spec Implementation Decisions; the full summary restructure stays ticket 04's).
- The pass record adds `rows_insufficient` beside the preserved keys; insufficiency-escape and empty-text rows are appended n-a WITHOUT replay or judge spend, so `context_replay` reads `n-a` there.
- Sample-mapping helpers `row_sample` / `ragas_dataset` are deleted (dead once the collections metrics take kwargs directly).
- CLI untouched per ticket scope: `--ragas` and its help text (which still names context recall/precision) stay exactly as-is for ticket 02 to replace.
