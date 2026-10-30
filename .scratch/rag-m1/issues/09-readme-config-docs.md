# 09: README + config documentation + provider recipes

**What to build:** The milestone document: a README that makes the repo usable by someone who was not in this conversation — the three commands with every flag, all config sections/options with defaults and effects, the provider-swap recipes (NVIDIA free tier acting as default, Ollama cloud and Mistral, local Ollama, vLLM commented, TEI-local vs hosted embeddings with the new-collection-plus-alias-switch semantics), the parse-cache/idempotency behaviors, the gold-page-offset probe documented as the prerequisite for trusting page metrics, the baseline-to-beat workflow, and pointers into the acceptance runbook.

**Blocked by:** 07, 08 (the final config surface and eval semantics must exist before documenting them).

**Status:** resolved

### 30 Oct 2026 — Resolution (orchestrator)

Branch `issue-09-readme` (kept, matching the kept `feat/*` convention), merged `--no-ff` to `milestone-1` (merge `47e1728`; feature `be57826`). Gates: docs-only change — the 357-test suite not re-run (357 confirmed via `pytest --collect-only`); every mechanical claim swept against source by the implementer and spot-verified by the orchestrator.

**Built** (`README.md`, 507 lines, + the spec.md Further Notes fulfillment record):
- **Landed alongside (commit `90eca64`)**: the implementer's pre-flight verification surfaced a real doc drift — ADR-0001's "milestone 1 starts local-TEI embeddings" anchor contradicts the ticket-04 operator decision. Resolved explicitly rather than papered over: **ADR-0003** records the supersedence (hosted OpenRouter free route active; TEI demoted to the composed LOCAL FALLBACK the base.yaml defaults still point at) and the `docker-compose.yml` header now states the config reality (Qdrant required; TEI started by compose but consulted only when a config overlay re-points embeddings at localhost:8081). The README anchors on `configs/default.yaml` as the authority on what is active.
- **Orchestrator fix before merge**: the README's `numeric_tolerance` illustration claimed `"23"` vs `"$0.023 billion"` matches — FALSE under the real matcher (scale suffixes multiply; verified `numeric_match(...)=False`). Replaced with the TRUE cross-scale form: `$23 billion` ≡ `$0.023 trillion` (verified `True`).
- README sections: Project layout · Quickstart (land mines first) · Command reference (all three CLIs, all 13 flags cross-checked against argparse, copy-paste examples) · Config reference (layering base→overlay→secrets-last, every section/option/default/effect; `eval.limit` documented honestly as a position the runner does not read) · Provider swap recipes + the embedding-model collection+alias rule · Data lifecycle (NEVER DELETE caches, results inventory) · Measurement praxis (digest gate FIRST, metric table, dense baseline numbers, question_type breakdown, free-pool pacing) · Answer behaviors · Reranker default-OFF · ragas optional with ~11 judge calls/row + staged-window pacing · Acceptance walkthrough (all five criteria → command → committed artifact → README section; states plainly it is the acceptance-runbook pointer surface) · Development.

**Verification performed**: all 32 cited artifact paths exist (`git ls-files`); exit-code claims match app sources; digest verdict `served = gold + 1 ✓` quoted verbatim; baseline numbers re-derived from the artifact's fractions (29/74 any-hit, 23/74 all-hit, 12/23 numeric); ADRs untouched by the implementer (orchestrator-owned fix).
- [x] README documents ingest, ask, and eval with all their flags, runnable copy-paste examples included
- [x] every config section and option is listed with its default and effect (serving.llm, embeddings, retrieval, reranker.enabled, eval.judge_llm, gold_page_offset, numeric_tolerance)
- [x] provider-swap recipes: "change an endpoint = config/env edit only," including the collection + alias switch rule for embedding-model changes (acceptance 4)
- [x] page metrics clearly documented as gated on the passage probe; dense-as-baseline workflow explained
- [x] reranker documented as implemented-but-default-off; ragas documented as optional with pacing expectations
- [x] Spec: spec.md (this directory) — section Further Notes (acceptance-surface checklist of all five acceptance criteria)
