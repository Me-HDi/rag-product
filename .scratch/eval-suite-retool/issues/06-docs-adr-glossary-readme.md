# 06: Docs — ADR-0004, glossary, README

**What to build:** The repo's language and guides match the retooled eval surface. One new ADR records the decision gut: the judged suite is answer-level (`faithfulness` + `answer_precision`/`answer_recall`) and REPLACED the judged retrieval metrics; judged calls for both modes stage across daily quota windows, resumable by `(financebench_id, mode)`. Glossary gains Faithfulness, Answer Precision, Answer Recall with Numeric-match's demotion note. README's command reference, config reference, and measurement praxis describe `--judge`, the judge-block knobs, the report/summary artifacts, and the staging honesty — no dead `--ragas` or retired-metric references; the old milestone numbers stay quoted as history only.

**Blocked by:** 05 (the final artifact set and cleanup state being documented).

**Status:** resolved

- [x] ADR recorded per the repo's ADR format: context, the metric-suite replacement decision (library choice, per-metric replay gating), quota-driven staging, and the consequences for comparisons (baseline re-anchored on the sample round).
- [x] Glossary entries: Faithfulness, Answer Precision (claim-level, answer vs gold), Answer Recall (claim-level, gold vs answer); Numeric match notes the detail-column role. No implementation details in the glossary.
- [x] README: command reference (flags incl. `--judge`), config reference (judge block + `atomicity`/`coverage`), measurement praxis (new suite, report/summary artifacts, coverage-count honesty, multi-window staging), all compared against the argparse/config sources.
- [x] No stale references anywhere: `--ragas`, `context_recall`/`context_precision` as eval metrics, or the old artifact names presented as current; history mentions say so explicitly.

## Comments

### 02 Nov 2026 — implemented on `feat/retool-06-docs` (agent worktree `retool-06`)

Docs-only; no code changes. Deliverables shipped:

- ADR-0004 at `docs/adr/0004-answer-level-judged-metrics-replace-the-judged-retrieval-metrics.md`, matching the precedent's heading/voice (`## Status`, `## Considered Options`, `## Consequences`). Records the retired judged retrieval metrics, the answer-level judged suite (library + per-metric replay gating), quota-driven staging, and consequences for baseline comparisons/history.
- Glossary: appended Faithfulness, Answer Precision, Answer Recall under the Metrics section; Numeric match now notes its detail-column role and counting behavior.
- README: command reference now lists `--judge none|dense|hybrid|both` (default `both`) and dropped `--ragas`; config reference renames the `eval.judge_llm` block description, updated judge findings, and adds optional `atomicity`/`coverage` rows (values low/high, both default `low` in the library); measurement praxis rewrites the deterministic/judged metric tables, report + summary artifact names, coverage-count honesty, multi-window staging, and states that `baseline.json` is absent until an explicit `--mark-baseline` run (numbers live on in git history); data lifecycle and project layout pointers updated to the new artifact family; docs/adr reading list adds ADR-0004.

Claim cross-check (every claim cited against a source):
- Flags (`--config`, `--mode`, `--limit`, `--ids-file`, `--mark-baseline`, `--judge`, `--results-dir`) and their choices/defaults verified against `apps/eval/__main__.py` `build_parser`.
- Config keys, defaults, atomicity/coverage vocabulary and defaults (`low`/`low`) verified against `src/rag_core/base.yaml`, `configs/default.yaml`, `src/rag_core/judging.py` (`FACTUAL_KNOBS` + `FactualCorrectness` signature from installed ragas 0.4.3).
- Artifact names/contracts (`*_judge.csv`, `*_report.csv`, `*_summary.csv`, `*_judge_manifest.json`, `n-a` cells) verified against `src/rag_core/judging.py`, `src/rag_core/reporting.py`, `src/rag_core/eval_summary.py`, `src/rag_core/eval.py`.
- Metric names and pass behavior verified against `.scratch/eval-suite-retool/spec.md`, ticket 01-05 comments, and src.
- Remaining stale references: `ragas_subset_ids.txt` / `ragas_smoke_ids_1row.txt` ARE committed current id files, so their names and the word "ragas" in them are kept intentionally; "ragas's own default 0.01" speaks of the library's temperature, not the retired flag.
- Verified no code changes and ran the offline suite: `uv run pytest -q` 392 passed, `uv run ruff check .` clean.
