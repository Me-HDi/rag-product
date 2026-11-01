# 06: Docs — ADR-0004, glossary, README

**What to build:** The repo's language and guides match the retooled eval surface. One new ADR records the decision gut: the judged suite is answer-level (`faithfulness` + `answer_precision`/`answer_recall`) and REPLACED the judged retrieval metrics; judged calls for both modes stage across daily quota windows, resumable by `(financebench_id, mode)`. Glossary gains Faithfulness, Answer Precision, Answer Recall with Numeric-match's demotion note. README's command reference, config reference, and measurement praxis describe `--judge`, the judge-block knobs, the report/summary artifacts, and the staging honesty — no dead `--ragas` or retired-metric references; the old milestone numbers stay quoted as history only.

**Blocked by:** 05 (the final artifact set and cleanup state being documented).

**Status:** ready-for-agent

- [ ] ADR recorded per the repo's ADR format: context, the metric-suite replacement decision (library choice, per-metric replay gating), quota-driven staging, and the consequences for comparisons (baseline re-anchored on the sample round).
- [ ] Glossary entries: Faithfulness, Answer Precision (claim-level, answer vs gold), Answer Recall (claim-level, gold vs answer); Numeric match notes the detail-column role. No implementation details in the glossary.
- [ ] README: command reference (flags incl. `--judge`), config reference (judge block + `atomicity`/`coverage`), measurement praxis (new suite, report/summary artifacts, coverage-count honesty, multi-window staging), all compared against the argparse/config sources.
- [ ] No stale references anywhere: `--ragas`, `context_recall`/`context_precision` as eval metrics, or the old artifact names presented as current; history mentions say so explicitly.
