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

**Full-74 ragas pass is STAGED** — user decision (27 Oct): judge a **stratified SUBSET first** (~15 rows, committed deterministic selection `results/eval/ragas_subset_ids.txt`; ~11 judge calls/row ≈ 4–5 free windows of 50). Full-74 extension remains available later by the same mechanics (remove the subset limiter or extend the ids file). The 0.0 recall/precision on the smoke row gets its read against the mixed subset (hits/misses/insuff/numeric all represented).
- [x] `--ragas` completes a dense run and appends the three judged metrics to the run's printed summary and artifacts *— proven live on a 1-row smoke (sidecar CSV + re-merged summary + cumulative manifest); the full-74 live pass is STAGED (resolution note above)*
- [x] judge is constructed from its own config block (own provider/base_url/model/key-env), never coupled to `serving.llm`
- [x] ragas pinned to 0.4.3 via the modern collections API; no deprecated wrapper path
- [x] temperature 0 on the judge; rate-limit backoff keeps the run self-paced rather than failing
- [x] completion time within expected free-tier pacing (~7–10 min for the full eval set), with a note in the docs that this changes with provider choice *— superseded by live reality: judge pools failed until cohere (11 judge calls/row, stop-records committed); the original 7–10 min estimate assumed a healthy single judge model*
- [x] Spec: spec.md (this directory) — sections Implementation Decisions (ragas), Further Notes (pins)

### 27–28 Oct 2026 — Subset window 1 + judge hardening (orchestrator)

**Window 1 (27 Oct, ~44 calls spent)**: resumed the committed 15-row subset (1 smoke row already judged) — 4 rows judged (`01198`, `01351`, plus `00216` and `00464`) before an exit-1 stop: the Cohere judge sent an **EMPTY content** body, the next parse re-ask carried it into the thread, OpenRouter 400'd "must have non-empty content" — a poisoned thread no retry can fix. Running subtotals after 5 judged rows: faith 56.9% / recall 20.0% / prec 9.7%; low recall+precision is consistent with the page-level finding (page-level contexts don't carry gold); replay all EXACT.

**Hardening** (commit `2817391`, gate 357 passed / ruff clean): an HTTP-200 with an EMPTY assistant body is refused **at the bridge** as a 502-class transient (one backoff, then a fresh identical attempt — the poisoned thread never gets built); `_stop_reason` routes both judge-shaped failures (empty-content detail, the "must have non-empty content" 400) to a `judge-error` class; `run_ragas` records the broken row n-a (`rows_judge_error`, `judge_error_ids`, `judge_error_detail`) and **continues** — one structurally-broken judge response can no longer end the window. Window-1 artifacts ride the next commits.

### 28 Oct 2026 — Subset window 2 (orchestrator) — hardening proven live

Fresh window, resumed the same command: **4 rows judged** (`01319` faith 33.3/recall 0/prec 25.0 — the highest precision yet; `10420`, `00799`, `04481` all 0.0), **3 rows skip-recorded n-a** (`00494` instructor `IncompleteOutputException` max_tokens; `00382`, `01912` empty-content) with the pass **continuing past them** (the new skip-and-record path, exercised live), then the **clean daily-quota 429 stop** — cumulative manifest carries `judge_calls 62, retries 8`, 3 rows remain (`00521`, `00606`, `00566`). Console evidence: `run_ragas_window2_console.txt`.

**Root cause now visible** (was hidden yesterday): the empty-content shape is `finish_reason='length'` with a full `reasoning` field and `content=None` — `cohere/north-mini-code:free` **spends the block's `max_tokens` 4096 on built-in reasoning tokens and has nothing left for the JSON** on large-context prompts (faithfulness over big reports). Both failed shapes are size-driven. Running totals after 8 scored rows (9 real + 3 n-a): faith 35.3% / recall 11.1% / prec 8.2%; replay 12/12 EXACT. Options for the next window: raise `eval.judge_llm.max_tokens` so content lands after the reasoning (free tier bills requests, not output tokens — no quota cost), and/or delete the 3 n-a CSV lines to let the resume re-judge them.

### 28 Oct 2026 — Window-3 prep staged (orchestrator)

- `eval.judge_llm.max_tokens` 4096→**8192** (commit `396a120`): cohere's reasoning trace consumed the whole 4096 on large prompts; the JSON needs headroom after the trace. **Probe ONE parked row (`00494`) before spending the window** — if OpenRouter 400s `max_tokens=8192` for this model, revert the pass to 4096 for the day. The code fallback (`judging.DEFAULT_MAX_TOKENS`) stays 4096; the model-specific bump lives in the config only.
- The 3 n-a rows (`00494`, `00382`, `01912`) were removed from `default_dense_ragas.csv` so the resume re-judges them; 6 rows in play tomorrow (3 remaining + 3 re-judged ≈ 66 calls > 50) → expect ~4 judged + the clean 429 stop + ~2 rows finishing the window after.
- **Discipline note (byte-noise incident)**: the live run's Windows CRLF writer left `\r`-noise inside trailing cells of a worktree copy of `results/eval/default_dense.csv` (git autocrlf masking made it appear only after an index refresh). The committed ledger is canonical and was restored verbatim; targeted suites are proven innocent. **Before committing artifacts: `git restore results/eval/<unintended>.csv`, force-add ONLY the intended files, and treat `results/eval/default_dense.csv` as byte-frozen from `ab95e57`.**
