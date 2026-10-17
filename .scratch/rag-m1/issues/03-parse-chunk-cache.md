# 03: Parse + chunk pipeline with parse cache (no store yet)

**What to build:** The ingest prerequisite, verifiable without any running services: each Filing on the doc-selection list is parsed by Docling and the parsed document is cached on disk keyed by filing identity, so a later re-chunk re-parses nothing. The HybridChunker tokenizes against the active embedding model; all chunk text flows through the single chunk-text builder (the future enrichment point); and every Chunk carries the full payload contract: doc_id, doc_name, served page (from Docling provenance), section_path, chunk_hash, text. Point identity is deterministic — uuid5 over doc_id and chunk_hash — making ingestion idempotency provable before any store exists.

**Blocked by:** 02 (doc-selection list drives what gets parsed).

**Status:** ready-for-agent

- [ ] parsing each Filing happens at most once across runs; a re-chunk run demonstrably hits the parse cache (e.g., cache-hit marker in logs)
- [ ] chunk payload carries all six contractual fields; served page comes from Docling provenance and responds to the document's own page numbering
- [ ] chunk text is assembled exclusively by the single chunk-text builder function (tested)
- [ ] chunk-id determinism is unit-tested: re-chunking the same Filing yields identical ids (uuid5 over doc_id + chunk_hash)
- [ ] demo artifact: per-filing chunk-count report plus a sample dump (one Filing) of a chunk with its provenance, verifiable against the PDF by eye
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (parsing/chunking/payload), Testing Decisions
