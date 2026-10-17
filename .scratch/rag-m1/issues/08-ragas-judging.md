# 08: ragas judging (--ragas)

**What to build:** The optional qualitative layer behind a flag: `eval run --ragas` extends a run with the three reference-based ragas metrics (faithfulness, context recall, context precision), computed on `ragas==0.4.3`'s modern collections API with a plain AsyncOpenAI judge construction. The judge gets its own config block — separate provider/base_url/model/key-env — and is never tied to the serving provider switch; temperature 0; the shared free tier's rate limits are handled by backoff, giving an expected ~7–10 min self-paced pass. Judge-embeddings config block exists and is documented as intentionally unbound this milestone (the chosen metrics are LLM-only).

**Blocked by:** 07 (eval CLI + result artifacts that ragas rows extend).

**Status:** ready-for-agent

- [ ] `--ragas` completes a dense run and appends the three judged metrics to the run's printed summary and artifacts
- [ ] judge is constructed from its own config block (own provider/base_url/model/key-env), never coupled to `serving.llm`
- [ ] ragas pinned to 0.4.3 via the modern collections API; no deprecated wrapper path
- [ ] temperature 0 on the judge; rate-limit backoff keeps the run self-paced rather than failing
- [ ] completion time within expected free-tier pacing (~7–10 min for the full eval set), with a note in the docs that this changes with provider choice
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (ragas), Further Notes (pins)
