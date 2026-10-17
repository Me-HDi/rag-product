# 04: Store + idempotent ingest path

**What to build:** Services and index: `docker compose` brings up Qdrant plus an active TEI container serving BAAI/bge-m3 through an OpenAI-compatible embeddings route (CPU image — no CUDA build supports this machine's GPU), and the `Embeddings` adapter speaks to it from config. Sparse vectors are computed client-side via FastEmbed's BM25 with IDF. The ingest CLI indexes every Chunk from the doc-selection list into the collection named after the embedding model with named dense (cosine) and sparse vectors, publishes the `docs_active` alias to that collection on success, and deletes the points of Filings no longer on the list. An explicit alias-control action switches `docs_active` between collections without re-ingest, fulfilling the embedding-swap story.

**Blocked by:** 03 (chunks must exist), 01 (compose/services, TEI, adapter seams).

**Status:** ready-for-agent

- [ ] `docker compose up` starts Qdrant and TEI; TEI serves the OpenAI-compatible embeddings route for the configured model with 1024 dimensions
- [ ] ingest CLI ingests the full doc-selection list; a stored point's payload matches its Chunks (spot check)
- [ ] a second ingest run provably creates no duplicate points (point count stable; acceptance criterion 1 of the milestone)
- [ ] shrinking the doc-selection list and re-ingesting deletes the removed Filings' points
- [ ] alias control can point `docs_active` at another collection and back, with reads following the alias
- [ ] ingest stage logging emitted per spec (JSONL, latencies and counts)
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (vector store), Further Notes (provider facts)
