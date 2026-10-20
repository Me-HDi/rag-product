# 04: Store + idempotent ingest path

**What to build:** Services and index: `docker compose` brings up Qdrant plus an active TEI container serving BAAI/bge-m3 through an OpenAI-compatible embeddings route (CPU image — no CUDA build supports this machine's GPU), and the `Embeddings` adapter speaks to it from config. Sparse vectors are computed client-side via FastEmbed's BM25 with IDF. The ingest CLI indexes every Chunk from the doc-selection list into the collection named after the embedding model with named dense (cosine) and sparse vectors, publishes the `docs_active` alias to that collection on success, and deletes the points of Filings no longer on the list. An explicit alias-control action switches `docs_active` between collections without re-ingest, fulfilling the embedding-swap story.

**Blocked by:** 03 (chunks must exist), 01 (compose/services, TEI, adapter seams).

**Status:** resolved

## Comments

### 19 Oct 2026 (second pause) — "stop now" #2

Halted again at user request. State: Qdrant **3,525 points** (verified live, unchanged); c-tail re-attempt ran ~7 min but embedded 0 points (failures: the same 3 Filings — NOT retried with quota; 0 prompt tokens suggests no calls left the process; diagnose at resume, don't assume quota). Parse cache **19/20** — one Filing mid-parse killed (per-filing resumable). **TEI container is no longer healthy/absent from `docker ps`** — restart with `docker compose up -d` at resume (only the local-fallback path needs it; active route is hosted). Remaining acceptance unchanged: c-tail → d prune-proof → e full-20 (parses the last Filing on demand) → f zero-request idempotent rerun → g payload spot-check → h alias trial. Quota probe evidence at resume: 1 cheap probe first.

Work halted mid-acceptance: all compute processes stopped at user request. State preserved on branch `feat/04-store-ingest` (commits through `325b892`/`6bc93cf` + earlier: adapter, ingest/alias commands, embed cache, per-Filing failure tolerance; 160 tests green, ruff clean). Acceptance (a) done (TEI healthy, bge-m3 1024d proven; Qdrant ready). Active route: OpenRouter `nvidia/nemotron-3-embed-1b:free`, native 2048-d, collection `docs_nvidia_nemotron_3_embed_1b_free_v1`; 3,525 points indexed (runs b + c partial). Parse cache: 17/20 Filings; 3 remain (JOHNSON_JOHNSON* pair, CVSHEALTH or BESTBUY subset — verify on resume). Free-tier quota (50 req/day; 429-capped; retry waits for the daily reset ~00:05 UTC) — remaining acceptance: c-tail → d shrink-deletion proof → e full-20 ingest + alias publish → f zero-request idempotent rerun (embed cache replays) → g payload spot-check → h alias trial. ### 20 Oct 2026 — Resolution (acceptance complete)

Branch `feat/04-store-ingest`, merged to `milestone-1` (code commits through 491b2c8; artifacts 106ca08). Full stack: `docker-compose.yml` (Qdrant + active TEI bge-m3 cpu, reranker/vLLM commented per ADR-0001); hosted embeddings route as ACTIVE config (`configs/default.yaml`: OpenRouter `nvidia/nemotron-3-embed-1b:free`, native 2048-d, no dimensions param, batch 256; TEI local remains the compose default path, bge-m3 1024-d proven live); fastembed `Qdrant/bm25` sparse (IDF) client-side; HybridChunker tokenizes against the active embed model (Nemotron-3-Embed-1B tokenizer, ungated). Collection `docs_nvidia_nemotron_3_embed_1b_free_v1`, deterministic point ids.

Acceptance proof: point-count sequence b→f in `results/ingest/point_counts.json` — warm 0→1,807; batch-256 heal 3,525→5,212 (3 Filings healed after a genuine 429-empty window); **prune proof: `--limit 3 --prune` deleted 3,405 stale points** (5,212→1,807); **full 20-Filing ingest: 1,807→10,034 points, `docs_active` alias published**; **milestone acceptance criterion 1: second full ingest 10,034→10,034 with ZERO embedding requests** (embed cache full replay; `data/embed_cache.jsonl`). Payload spot-checks ×2 PASS (six contractual fields each). Alias canary ×2 PASS (scratch collection round-trip + back). Final corpus: 10,034 points / 10,150 chunks (116 duplicate chunk-hash ids collapse onto shared deterministic point ids). Spend: 36 requests / 2.1M prompt tokens (free). Gates: 170 tests passed, ruff clean.

Stopping here per standing user instruction — tickets 06–09 remain parked.

- [ ] `docker compose up` starts Qdrant and TEI; TEI serves the OpenAI-compatible embeddings route for the configured model with 1024 dimensions
- [ ] ingest CLI ingests the full doc-selection list; a stored point's payload matches its Chunks (spot check)
- [ ] a second ingest run provably creates no duplicate points (point count stable; acceptance criterion 1 of the milestone)
- [ ] shrinking the doc-selection list and re-ingesting deletes the removed Filings' points
- [ ] alias control can point `docs_active` at another collection and back, with reads following the alias
- [ ] ingest stage logging emitted per spec (JSONL, latencies and counts)
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (vector store), Further Notes (provider facts)
