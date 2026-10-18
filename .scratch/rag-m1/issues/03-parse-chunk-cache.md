# 03: Parse + chunk pipeline with parse cache (no store yet)

**What to build:** The ingest prerequisite, verifiable without any running services: each Filing on the doc-selection list is parsed by Docling and the parsed document is cached on disk keyed by filing identity, so a later re-chunk re-parses nothing. The HybridChunker tokenizes against the active embedding model; all chunk text flows through the single chunk-text builder (the future enrichment point); and every Chunk carries the full payload contract: doc_id, doc_name, served page (from Docling provenance), section_path, chunk_hash, text. Point identity is deterministic — uuid5 over doc_id and chunk_hash — making ingestion idempotency provable before any store exists.

**Blocked by:** 02 (doc-selection list drives what gets parsed).

**Status:** resolved

- [x] parsing each Filing happens at most once across runs; a re-chunk run demonstrably hits the parse cache (e.g., cache-hit marker in logs)
- [x] chunk payload carries all six contractual fields; served page comes from Docling provenance and responds to the document's own page numbering
- [x] chunk text is assembled exclusively by the single chunk-text builder function (tested)
- [x] chunk-id determinism is unit-tested: re-chunking the same Filing yields identical ids (uuid5 over doc_id + chunk_hash)
- [x] demo artifact: per-filing chunk-count report plus a sample dump (one Filing) of a chunk with its provenance, verifiable against the PDF by eye
- [x] Spec: spec.md (this directory) — sections Implementation Decisions (parsing/chunking/payload), Testing Decisions

## Resolution

Branch `feat/03-parse-chunk-cache`, merged to `milestone-1`. `rag_core.parsing` (config-driven knobs in base.yaml `parsing:` — ocr/table_mode/num_threads; parse cache keyed `<doc_name>-<pdf_sha256>-docling-<v>` under `data/parse_cache/`; **10 Filings parsed: 1,593 pages → 5,131 Chunks**; byte-stable repeat runs; page coverage 98.6–100% per Filing; 824 tables, none caption-referenced ⇒ TableFormer ACCURATE kept ON). `rag_core.chunking` (HybridChunker on the active bge-m3 tokenizer; single enrichment point `assemble_chunk_text`; six-field payload; `point_id = uuid5(doc_id, chunk_hash)`). Worker `chunk --limit N` with `cached`/`ocr`/`num_threads` stage logs; fresh-vs-cache 49× repeat speedup (5,993 s → ~121 s). Gates: 73 tests passed, ruff clean.
Measured finding: the inherited parser already ran OCR-off — per-page rate is dominated by layout+TableFormer CPU inference (BOEING ~3.56 s/page vs ~3.68 s/page OCR-era). The knobs' real value is config-driven semantics + the cache, not throughput.
Deferred: the remaining 10 Filings of the doc-selection list parse on-demand during ticket 04's full ingest (same cache mechanism; no re-parse of these 10).
