# 04: Store + idempotent ingest path

**What to build:** Services and index: `docker compose` brings up Qdrant plus an active TEI container serving BAAI/bge-m3 through an OpenAI-compatible embeddings route (CPU image — no CUDA build supports this machine's GPU), and the `Embeddings` adapter speaks to it from config. Sparse vectors are computed client-side via FastEmbed's BM25 with IDF. The ingest CLI indexes every Chunk from the doc-selection list into the collection named after the embedding model with named dense (cosine) and sparse vectors, publishes the `docs_active` alias to that collection on success, and deletes the points of Filings no longer on the list. An explicit alias-control action switches `docs_active` between collections without re-ingest, fulfilling the embedding-swap story.

**Blocked by:** 03 (chunks must exist), 01 (compose/services, TEI, adapter seams).

**Status:** claimed

## Comments

### 19 Oct 2026 (second pause) — "stop now" #2

Halted again at user request. State: Qdrant **3,525 points** (verified live, unchanged); c-tail re-attempt ran ~7 min but embedded 0 points (failures: the same 3 Filings — NOT retried with quota; 0 prompt tokens suggests no calls left the process; diagnose at resume, don't assume quota). Parse cache **19/20** — one Filing mid-parse killed (per-filing resumable). **TEI container is no longer healthy/absent from `docker ps`** — restart with `docker compose up -d` at resume (only the local-fallback path needs it; active route is hosted). Remaining acceptance unchanged: c-tail → d prune-proof → e full-20 (parses the last Filing on demand) → f zero-request idempotent rerun → g payload spot-check → h alias trial. Quota probe evidence at resume: 1 cheap probe first.

Work halted mid-acceptance: all compute processes stopped at user request. State preserved on branch `feat/04-store-ingest` (commits through `325b892`/`6bc93cf` + earlier: adapter, ingest/alias commands, embed cache, per-Filing failure tolerance; 160 tests green, ruff clean). Acceptance (a) done (TEI healthy, bge-m3 1024d proven; Qdrant ready). Active route: OpenRouter `nvidia/nemotron-3-embed-1b:free`, native 2048-d, collection `docs_nvidia_nemotron_3_embed_1b_free_v1`; 3,525 points indexed (runs b + c partial). Parse cache: 17/20 Filings; 3 remain (JOHNSON_JOHNSON* pair, CVSHEALTH or BESTBUY subset — verify on resume). Free-tier quota (50 req/day; 429-capped; retry waits for the daily reset ~00:05 UTC) — remaining acceptance: c-tail → d shrink-deletion proof → e full-20 ingest + alias publish → f zero-request idempotent rerun (embed cache replays) → g payload spot-check → h alias trial. To resume: say "continue from 04"; do NOT delete `data/embed_cache.jsonl` or the parse cache.

- [ ] `docker compose up` starts Qdrant and TEI; TEI serves the OpenAI-compatible embeddings route for the configured model with 1024 dimensions
- [ ] ingest CLI ingests the full doc-selection list; a stored point's payload matches its Chunks (spot check)
- [ ] a second ingest run provably creates no duplicate points (point count stable; acceptance criterion 1 of the milestone)
- [ ] shrinking the doc-selection list and re-ingesting deletes the removed Filings' points
- [ ] alias control can point `docs_active` at another collection and back, with reads following the alias
- [ ] ingest stage logging emitted per spec (JSONL, latencies and counts)
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (vector store), Further Notes (provider facts)
