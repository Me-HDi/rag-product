# 09: README + config documentation + provider recipes

**What to build:** The milestone document: a README that makes the repo usable by someone who was not in this conversation — the three commands with every flag, all config sections/options with defaults and effects, the provider-swap recipes (NVIDIA free tier acting as default, Ollama cloud and Mistral, local Ollama, vLLM commented, TEI-local vs hosted embeddings with the new-collection-plus-alias-switch semantics), the parse-cache/idempotency behaviors, the gold-page-offset probe documented as the prerequisite for trusting page metrics, the baseline-to-beat workflow, and pointers into the acceptance runbook.

**Blocked by:** 07, 08 (the final config surface and eval semantics must exist before documenting them).

**Status:** ready-for-agent

- [ ] README documents ingest, ask, and eval with all their flags, runnable copy-paste examples included
- [ ] every config section and option is listed with its default and effect (serving.llm, embeddings, retrieval, reranker.enabled, eval.judge_llm, gold_page_offset, numeric_tolerance)
- [ ] provider-swap recipes: "change an endpoint = config/env edit only," including the collection + alias switch rule for embedding-model changes (acceptance 4)
- [ ] page metrics clearly documented as gated on the passage probe; dense-as-baseline workflow explained
- [ ] reranker documented as implemented-but-default-off; ragas documented as optional with pacing expectations
- [ ] Spec: spec.md (this directory) — section Further Notes (acceptance-surface checklist of all five acceptance criteria)
