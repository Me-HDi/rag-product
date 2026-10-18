# 05: Gold-page-offset probe command

**What to build:** The page-metrics safety gate as a small command: for 10 Questions (deterministic sample including at least one with gold page 0), print the gold evidence passage directly beside the parsed text of the served pages at positions N and N+1, where N is the mapped position of that Question's gold page. The pure gold-page-offset mapping (gold pages are published 0-indexed; served pages are 1-indexed) is unit-tested here, and the command's output carries a clear verdict so a human confirms the offset before any page metric is trusted — until then, page metrics stay gated.

**Blocked by:** 03 (parse cache + provenance needed), 02 (Questions).

**Status:** resolved

- [x] gold-page-offset mapping function unit-tested (0-indexed gold → 1-indexed served)
- [x] command prints, for the sample Questions, gold evidence text adjacent to parsed page text for both candidate pages
- [x] the output states the confirmed offset verdict explicitly (e.g., "served = gold + 1 ✓" or a contradiction note)
- [x] the sample includes at least one Question with gold page 0
- [x] Spec: spec.md (this directory) — sections Implementation Decisions (page-metric gating), Problem Statement context

## Resolution

Branch `feat/05-page-offset-probe`, merged to `milestone-1`. `rag_core.page_offset` (additive mapping with explicit out-of-range errors), `python -m apps.worker digest` (deterministic strided 10-Question sample from the cached pool, page-0 anchor rule, digest blocks with gold evidence beside parsed pages N/N+1, per-Question + overall verdicts; enrichment: `page_text` includes TableFormer cells — VERIZON p.55 went from 0.05 to 0.99 line coverage; normalized matching with ≥80% line-coverage fallback). Live run: ALL parses `cached: true`; verdict **`served = gold + 1 ✓`** on all 10 Questions incl. gold page 0 (financebench_id_00476, AMERICANEXPRESS cover page). Human confirmation (orchestrator, reading results/page-offset/digest.md): **offset = 1 confirmed; page metrics un-gated**; config untouched by the probe. Gates: 107 tests passed, ruff clean. Artifacts committed: results/page-offset/{digest.md,stage_logs.jsonl}.
