# 07: Eval run — deterministic metrics, CSV, summary, stored baseline

**What to build:** The measurement slice: the eval CLI runs the full eval set (or a `--limit` subset) with a named config, answering every Question through `pipeline.answer` and scoring retrieval deterministically. It writes a per-Question CSV honoring the full column contract (Question, type, gold doc and pages, retrieved doc/pages, hits, answer, gold answer, numeric_match), prints a summary broken down by Question type, and implements the metric suite: filing-level and served-page hit@k (reported as "any gold page" and "all gold pages"), page-level MRR, and numeric match (numbers extracted from answer and gold; relative tolerance, default 1%, with unit and rounding normalization). Page metrics respect the offset confirmed by ticket 05. The dense run is stored as the official baseline-to-beat; results are committed, the config name travels with every result.

**Blocked by:** 06 (answer path), 05 (page metrics gated on confirmed offset), 04 (retrieval — satisfied through 06's chain).

**Status:** ready-for-agent

- [ ] eval CLI `run --config <name>` produces the per-Question CSV with the full column contract and the type-broken printed summary for both dense and hybrid runs
- [ ] the eval row-scorer pure function is tested (any/all gold-page hit@k, page MRR)
- [ ] numeric match tested: relative tolerance (default 1%), unit/rounding normalization
- [ ] `--limit` produces a valid partial run; full run covers all 74 eval-set Questions
- [ ] the dense run is saved and marked as the official baseline-to-beat; results CSVs are committed
- [ ] the resolved config name is recorded with the run; temperature 0 throughout the answer path
- [ ] Spec: spec.md (this directory) — sections Solution (metrics), Implementation Decisions, Testing Decisions (row-scorer addition)
