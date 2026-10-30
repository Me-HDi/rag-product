# 10: Chunk-level evidence metrics (containment, not just page identity)

**What to build:** The text-level counterpart to the eval metric suite: measure whether a retrieved chunk actually CONTAINS the evidence passage, not merely whether it sits on a gold page. Anchors + four metrics + a three-way failure funnel, all computable offline (zero quota) over the existing ledgers.

**Evidence anchors** (the per-Question strings whose presence in a chunk's text certifies evidence):
- **number anchors** (mechanical, all applicable Questions): the gold answer's normalized numbers must appear in the chunk text — normalization matches the existing numeric-match rules (thousands separators, $/%, B/M/T scale words, parentheses negatives). Near-zero false positives on FinanceBench numeric Questions.
- **passage anchors** (the qualitative/policy Questions): the evidence sentence(s) on the gold page, matched by token-set containment — lowercased, whitespace-collapsed, order-tolerant with gaps (Docling parse artifacts make exact substring brittle). Built once via a staged evidence-snippet pass: replay tool + `data/parse_cache/` page text + local Qdrant scroll by (doc_name, page), human-eyeball verification, committed as `data/evidence_anchors.json` (a small file; the eval set keeps its shape).

**Metrics over the top-k list** (extend `rag_core/eval.py` as pure, tested row functions, mirroring the page-level suite):
- `evidence_hit@k` — any retrieved chunk contains an anchor (the text-level replacement for "any_pg").
- `evidence_all@k` — ALL required anchors present somewhere in top-k (multi-evidence Questions graded only here).
- `evidence_mrr` — 1/rank of the first anchor-bearing chunk.
- `citation_evidence_precision` — of the chunks the answer cited `[n]` markers → mechanical rank mapping exactly as prompts resolve them, the fraction that contained an anchor; isolates generation-side waste.

**Batch replay sidecar**: chunk bodies are NOT in the ledger (fingerprint-only), so one offline batch replay per mode writes `results/eval/chunks_default_<mode>.csv` (financebench_id, rank, doc_name, served page, chunk_hash, text-hash/text for containment scoring). It reuses the replay engine with the embed cache (0 hosted requests; deterministic EXACT-MATCH dense, SET-MATCH hybrid — set-based evidence metrics are order-blind; evidence_mrr inherits the same RRF tie caveat the hybrid ledger already carries).

**Three-way failure funnel** (the per-Question verdict the tickets 08+ tuning actually needs):
1. **corpus miss** — anchor in NO chunk of the gold page, even scanning the whole collection locally (Qdrant scroll by doc+page): indicts parse/chunking (sharder cut or ate the evidence).
2. **retrieval miss** — in the corpus, not in top-k (fetch top 16/32 via replay to distinguish depth vs order): indicts embeddings/fusion — the reranker tuning target.
3. **generation miss** — anchor in top-k but answer wrong/uncited/insufficient: indicts prompt contract → ragas (ticket 08) priority area.

**Blocked by:** none within milestone 1 — **out of milestone-1 scope** (see status note).
**Ideally run after:** the full 74×2 ledger is complete, so the funnel reads the complete eval population.

**Status:** wontfix (for milestone 1)

### 30 Oct 2026 — Removed from milestone-1 scope (orchestrator)

Orchestrator decision: ticket 10 is **not part of milestone 1** — it stays parked here as a labeled future item, not a milestone-1 deliverable. Nothing shipped, nothing removed; the design above remains intact for a later pass. Kept facts that outlive the scoping decision:
- The open text-level question ("does a retrieved chunk actually CONTAIN the evidence, not merely sit on a gold page") is recorded in `07-eval-baseline.md` as the funnel motivation.
- The three-way failure-corpus / retrieval / generation mapping is the tuning-direction input; the reranker conversion lever from the hybrid ticket's matched-pairs read is target #1 when this slice gets scheduled.
- Milestone 1 therefore closes with: ragas subset windows (3 rows remain + 3 re-judged at `max_tokens` 8192, probe first) and the final code-review pass.

- [ ] number-anchor and passage-containment scorers are pure functions with offline tests (normalization cases: separators, $/%, B/M/T, parentheses negatives, whitespace/ligature artifacts, split-across-boundary negatives)
- [ ] `evidence_hit@k`, `evidence_all@k`, `evidence_mrr`, `citation_evidence_precision` appear in the printed type-broken summary and per-row CSV, clearly separated from the page-level suite
- [ ] `data/evidence_anchors.json` staged and committed; construction documented (mechanical number anchors + verified passage anchors)
- [ ] batch replay sidecar command produces `results/eval/chunks_default_<mode>.csv` for all committed ledger rows at zero hosted-request cost
- [ ] three-way funnel printed per type (corpus / retrieval / generation miss, with row ids); funnel documented as the tuning-direction input for tickets 08+
- [ ] Spec: spec.md (this directory) — sections Solution (evidence metrics), Implementation Decisions (anchors, sidecar)
