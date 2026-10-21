# 07: Eval run — deterministic metrics, CSV, summary, stored baseline

**What to build:** The measurement slice: the eval CLI runs the full eval set (or a `--limit` subset) with a named config, answering every Question through `pipeline.answer` and scoring retrieval deterministically. It writes a per-Question CSV honoring the full column contract (Question, type, gold doc and pages, retrieved doc/pages, hits, answer, gold answer, numeric_match), prints a summary broken down by Question type, and implements the metric suite: filing-level and served-page hit@k (reported as "any gold page" and "all gold pages"), page-level MRR, and numeric match (numbers extracted from answer and gold; relative tolerance, default 1%, with unit and rounding normalization). Page metrics respect the offset confirmed by ticket 05. The dense run is stored as the official baseline-to-beat; results are committed, the config name travels with every result.

**Blocked by:** 06 (answer path), 05 (page metrics gated on confirmed offset), 04 (retrieval — satisfied through 06's chain).

**Status:** claimed

### 21 Oct 2026 — claimed (orchestrator)

- **Budget reality (user declines OpenRouter credits):** full 74-Q × 2-mode eval = ~222 free-tier requests (74 query embeds + 148 chats) ≈ 4.5 daily windows of 50. Today (~48 remaining after probe): the runner + seam tests (free) + a **deterministic stratified 12-Question day-1 sample** (≈36 requests, committed id list) — dense sample run stored as the official baseline, hybrid as comparison. The runner must be append-only + **resumable**: rows keyed `(financebench_id, mode)`, existing rows skipped, a daily-quota 429 stops cleanly keeping artifacts. Full coverage extends across future days on user "continue eval" pings (or credits).
- ADR-0002 (transient 5xx retries) is live to protect rows mid-run; the daily-429 stop path is seam-tested, not burned live.
- Multi-number gold answers exist in the eval set (e.g. 3M capex-intensity carries 3 numbers) — the numeric-match rule must define such cases and be tested.
- ragas stays OUT of this ticket (it is ticket 08's slice).

- [ ] eval CLI `run --config <name>` produces the per-Question CSV with the full column contract and the type-broken printed summary for both dense and hybrid runs
- [ ] the eval row-scorer pure function is tested (any/all gold-page hit@k, page MRR)
- [ ] numeric match tested: relative tolerance (default 1%), unit/rounding normalization
- [ ] `--limit` produces a valid partial run; full run covers all 74 eval-set Questions
- [ ] the dense run is saved and marked as the official baseline-to-beat; results CSVs are committed
- [ ] the resolved config name is recorded with the run; temperature 0 throughout the answer path
- [ ] Spec: spec.md (this directory) — sections Solution (metrics), Implementation Decisions, Testing Decisions (row-scorer addition)
