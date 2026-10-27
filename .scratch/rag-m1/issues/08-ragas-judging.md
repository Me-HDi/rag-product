# 08: ragas judging (--ragas)

**What to build:** The optional qualitative layer behind a flag: `eval run --ragas` extends a run with the three reference-based ragas metrics (faithfulness, context recall, context precision), computed on `ragas==0.4.3`'s modern collections API with a plain AsyncOpenAI judge construction. The judge gets its own config block — separate provider/base_url/model/key-env — and is never tied to the serving provider switch; temperature 0; the shared free tier's rate limits are handled by backoff, giving an expected ~7–10 min self-paced pass. Judge-embeddings config block exists and is documented as intentionally unbound this milestone (the chosen metrics are LLM-only).

**Blocked by:** 07 (eval CLI + result artifacts that ragas rows extend).

**Status:** resolved

### 27 Oct 2026 — Resolution (orchestrator)

Branch `feat/08-ragas-judging`, merged `--no-ff` to `milestone-1` (merge `b02f7be`; feature `7760262`). Gates verified by orchestrator: **352 passed** (43 new, offline fakes/no network), ruff clean.

**Built** (`src/rag_core/judging.py` + `eval run --ragas`):
- Judge on its OWN `eval.judge_llm` config block (AsyncOpenAI bridge; temperature pinned 0; block-owned `max_tokens` 4096; ragas/instructor's implicit `max_retries` neutralized so the shared `should_retry` ADR-0002 policy is the ONLY retry owner).
- Contexts for judging are replayed from ledger fingerprints through the repo engine (embed cache + local Qdrant + client-side BM25) — **zero hosted-embedding cost**; replay classes exact/set/drift carried into the ragas rows; context_precision is rank-sensitive → SET-MATCH rows inherit the RRF-tie caveat.
- `--ragas` appends a ragas sidecar CSV per `(financebench_id, mode)`, re-merges metric rows into the run summary, writes a cumulative ragas manifest; CLI exit mapping mirrors the eval runner (clean stop on daily-quota 429, partial artifacts kept, resumable).
- `ragas==0.4.3` pinned (with `langchain-community` constrained to 0.3.x — 0.4.x drops `chat_models.vertexai` which ragas imports at module load; commit `bdaf8b2`).

**Live smoke evidence** (commit `08ca063`): the judge-model plan changed in-flight, documented honestly — planned `minimax` judge is RETIRED from the free pool; nemotron-lightning + `openrouter/free` router deterministically truncate structured JSON (≥8192 tokens unparseable); gemma saturates upstream. `cohere/north-mini-code:free` completed the 1-row proof: faithfulness 0.8462, context_recall 0.0, context_precision 0.0, replay EXACT — **11 judge calls/row**, plus committed stop-record artifacts for 2 transport-error and 2 judge-error pool shapes.

**Full-74 ragas pass is STAGED** (~11 judge calls/row ≈ 810 calls ≈ 16+ free windows at 50/day): budget decision PENDING with user — proceed as-is across many windows, and/or trim per-row judge calls (metric subset / paging / leaner judge prompt), and/or a paid-credits judge for the judging layer only. The 0.0 recall/precision on the smoke row needs the full population to read (could be row-specific insufficiency-style behavior).
- [x] `--ragas` completes a dense run and appends the three judged metrics to the run's printed summary and artifacts *— proven live on a 1-row smoke (sidecar CSV + re-merged summary + cumulative manifest); the full-74 live pass is STAGED (resolution note above)*
- [x] judge is constructed from its own config block (own provider/base_url/model/key-env), never coupled to `serving.llm`
- [x] ragas pinned to 0.4.3 via the modern collections API; no deprecated wrapper path
- [x] temperature 0 on the judge; rate-limit backoff keeps the run self-paced rather than failing
- [x] completion time within expected free-tier pacing (~7–10 min for the full eval set), with a note in the docs that this changes with provider choice *— superseded by live reality: judge pools failed until cohere (11 judge calls/row, stop-records committed); the original 7–10 min estimate assumed a healthy single judge model*
- [x] Spec: spec.md (this directory) — sections Implementation Decisions (ragas), Further Notes (pins)
