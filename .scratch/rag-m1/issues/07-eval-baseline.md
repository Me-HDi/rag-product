# 07: Eval run — deterministic metrics, CSV, summary, stored baseline

**What to build:** The measurement slice: the eval CLI runs the full eval set (or a `--limit` subset) with a named config, answering every Question through `pipeline.answer` and scoring retrieval deterministically. It writes a per-Question CSV honoring the full column contract (Question, type, gold doc and pages, retrieved doc/pages, hits, answer, gold answer, numeric_match), prints a summary broken down by Question type, and implements the metric suite: filing-level and served-page hit@k (reported as "any gold page" and "all gold pages"), page-level MRR, and numeric match (numbers extracted from answer and gold; relative tolerance, default 1%, with unit and rounding normalization). Page metrics respect the offset confirmed by ticket 05. The dense run is stored as the official baseline-to-beat; results are committed, the config name travels with every result.

**Blocked by:** 06 (answer path), 05 (page metrics gated on confirmed offset), 04 (retrieval — satisfied through 06's chain).

**Status:** claimed

### 21 Oct 2026 — claimed (orchestrator)

- **Budget reality (user declines OpenRouter credits):** full 74-Q × 2-mode eval = ~222 free-tier requests (74 query embeds + 148 chats) ≈ 4.5 daily windows of 50. Today (~48 remaining after probe): the runner + seam tests (free) + a **deterministic stratified 12-Question day-1 sample** (≈36 requests, committed id list) — dense sample run stored as the official baseline, hybrid as comparison. The runner must be append-only + **resumable**: rows keyed `(financebench_id, mode)`, existing rows skipped, a daily-quota 429 stops cleanly keeping artifacts. Full coverage extends across future days on user "continue eval" pings (or credits).
- ADR-0002 (transient 5xx retries) is live to protect rows mid-run; the daily-429 stop path is seam-tested, not burned live.
- Multi-number gold answers exist in the eval set (e.g. 3M capex-intensity carries 3 numbers) — the numeric-match rule must define such cases and be tested.
- ragas stays OUT of this ticket (it is ticket 08's slice).

**Status:** resolved

- [x] eval CLI `run --config <name>` produces the per-Question CSV with the full column contract and the type-broken printed summary for both dense and hybrid runs
- [x] the eval row-scorer pure function is tested (any/all gold-page hit@k, page MRR)
- [x] numeric match tested: relative tolerance (default 1%), unit/rounding normalization
- [ ] `--limit` produces a valid partial run; full run covers all 74 eval-set Questions *— runner covers the full set; the live full run is STAGED across free daily windows (quota): **day-1** = stratified 12-Q sample; **day-2** = +27 dense rows → dense 39/74, hybrid 12/74; **day-3** (23 Oct) = hybrid pass +40 rows → hybrid 52/74; **day-4** (24 Oct) = dense pass +34 rows until clean stop → **dense 73/74** (only `financebench_id_00566` left), hybrid 52/74. All 23 remaining rows have dense rows → embeds are free cache replays; ≈ 23 chats ≈ 1 window. Resume any day: `uv run python -m apps.eval run --config default --mode both`.*
- [x] the dense run is saved and marked as the official baseline-to-beat; results CSVs are committed
- [x] the resolved config name is recorded with the run; temperature 0 throughout the answer path
- [x] Spec: spec.md (this directory) — sections Solution (metrics), Implementation Decisions, Testing Decisions (row-scorer addition)

### 21 Oct 2026 — Resolution

Branch `feat/07-eval-baseline`, merged to `milestone-1` (merge `21acfb2`, code through `c7680c2`). Built: `rag_core/eval.py` (metric suite + numeric matching + resumable append-only runner), `apps/eval` CLI (`run --config <name> --mode dense|hybrid|both --limit --ids-file --mark-baseline`), 44 offline tests (261 → **309**, all fakes/no network), ruff clean. Metric semantics (docstring-verbatim): filing_hit; any/all gold-page hit@k via the config's `gold_page_offset` (=1, consumed not hardcoded); page MRR = 1/rank of first served-gold-page Chunk (overlaps don't inflate); numeric match = any gold number matched within tolerance `|a−g| <= t·|g|` (t=0.01, boundary INCLUSIVE), units/scales normalized (thousands separators, $/%, B/M/T), `[n]` markers stripped, insufficiency or no-number gold → n-a.

**Live acceptance on the staged day-1 sample** (12 financebench_ids stratified across 7 Filings + reasoning types, committed in `results/eval/sample_day1.txt`; the two ticket-06-warmed question texts excluded):

| Run | filing | any_pg | all_pg | page_mrr | numeric |
|---|---|---|---|---|---|
| **dense (OFFICIAL baseline, marked in `baseline.json`)** | 100% | 50.0% | 41.7% | 0.3948 | 50.0% (2/4 applicable) |
| hybrid (comparison) | 100% | 50.0% | 33.3% | 0.3835 | 33.3% |

Spend: 24 chats + 12 fresh embeds = 36 confirmed of ~48 budget (retries uninstrumented; honest total ≈ 36–44). Resume semantics proven live TWICE: dense marker regeneration skipped 12/12 at **zero requests**; a mid-run crash resumed with 2 rows skipped + 10 written. Daily-quota 429 stops clean (exit 0, remaining ids in manifest); other TransportErrors exit 1 — both offline-tested. **Bonus hardening live-discovered**: an HTTP-200 chat body without `choices` crashed a generation → now classified 502-class and retried per ADR-0002 (`c7680c2`, +6 transport tests).

Reading for 08+: filing identification is SOLVED; the binding constraint is page-level retrieval (any-gold 50%, multi-gold-page coverage weak) — the next tuning target. Baseline-to-beat (config `default`, dense): filing ≥ 1.0, any ≥ 0.5, all ≥ 0.417, MRR ≥ 0.395, numeric ≥ 0.5 (on applicable subset).
- [ ] the resolved config name is recorded with the run; temperature 0 throughout the answer path
- [ ] Spec: spec.md (this directory) — sections Solution (metrics), Implementation Decisions, Testing Decisions (row-scorer addition)
