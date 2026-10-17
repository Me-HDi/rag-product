# 05: Gold-page-offset probe command

**What to build:** The page-metrics safety gate as a small command: for 10 Questions (deterministic sample including at least one with gold page 0), print the gold evidence passage directly beside the parsed text of the served pages at positions N and N+1, where N is the mapped position of that Question's gold page. The pure gold-page-offset mapping (gold pages are published 0-indexed; served pages are 1-indexed) is unit-tested here, and the command's output carries a clear verdict so a human confirms the offset before any page metric is trusted — until then, page metrics stay gated.

**Blocked by:** 03 (parse cache + provenance needed), 02 (Questions).

**Status:** ready-for-agent

- [ ] gold-page-offset mapping function unit-tested (0-indexed gold → 1-indexed served)
- [ ] command prints, for the sample Questions, gold evidence text adjacent to parsed page text for both candidate pages
- [ ] the output states the confirmed offset verdict explicitly (e.g., "served = gold + 1 ✓" or a contradiction note)
- [ ] the sample includes at least one Question with gold page 0
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (page-metric gating), Problem Statement context
