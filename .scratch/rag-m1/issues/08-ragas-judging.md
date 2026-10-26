# 08: ragas judging (--ragas)

**What to build:** The optional qualitative layer behind a flag: `eval run --ragas` extends a run with the three reference-based ragas metrics (faithfulness, context recall, context precision), computed on `ragas==0.4.3`'s modern collections API with a plain AsyncOpenAI judge construction. The judge gets its own config block — separate provider/base_url/model/key-env — and is never tied to the serving provider switch; temperature 0; the shared free tier's rate limits are handled by backoff, giving an expected ~7–10 min self-paced pass. Judge-embeddings config block exists and is documented as intentionally unbound this milestone (the chosen metrics are LLM-only).

**Blocked by:** 07 (eval CLI + result artifacts that ragas rows extend).

**Status:** claimed

### 26 Oct 2026 — claimed (orchestrator)

- The full 74×2 ledger is COMPLETE (dense baseline marked on all 74 rows). This ticket wires the qualitative layer; the live judging rides the same staged-quota discipline.
- **Budget plan for today** (~50 fresh requests): implementer builds + offline-tests everything, then a small live SMOKE (a handful of rows, ~10–15 judge calls) to prove the judge transport 429-handling + artifact append end-to-end. The full-74 ragas pass (≈74 rows × ~3 judge calls ≈ 220+ calls) is STAGED across later free windows like the eval was.
- Reuse, do not rebuild, per ADR-0002: shared `should_retry` classifier family for the judge transport; daily-quota 429 → clean stop/resume (append-only ragas rows); transient 5xx/200-no-choices → retried within budget.
- Chunk bodies are NOT in the CSV (fingerprint contract from 07) — for judging contexts (and future reruns), replay them from the embed cache + local Qdrant with the repo's own engine (see root `replay_chunks_per_question.py` for the exact mechanics; all 74 dense rows have cached vectors, so contexts cost 0 hosted requests).
- [ ] `--ragas` completes a dense run and appends the three judged metrics to the run's printed summary and artifacts
- [ ] judge is constructed from its own config block (own provider/base_url/model/key-env), never coupled to `serving.llm`
- [ ] ragas pinned to 0.4.3 via the modern collections API; no deprecated wrapper path
- [ ] temperature 0 on the judge; rate-limit backoff keeps the run self-paced rather than failing
- [ ] completion time within expected free-tier pacing (~7–10 min for the full eval set), with a note in the docs that this changes with provider choice
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (ragas), Further Notes (pins)
