# 06: Retrieval + answering end-to-end (the ask path)

**What to build:** The first full answering path against the real index: the LLM adapter (an OpenAI-compatible chat endpoint resolved entirely from config/env — NVIDIA free tier by default — temperature 0, retry/backoff on rate-limit responses), the prompt construction (numbered sources, [n] Citation markers, units and a brief calculation stated for numeric Questions, explicit insufficiency statement when sources don't support an answer, English answers), the `Retriever` behind its interface with dense mode and hybrid mode (dense + sparse prefetch fused with RRF via the Query API), `reranker.enabled` gating the (implemented, TEI-shaped) `Reranker` which stays off by default, per-stage JSONL logs, and the ask CLI exposing `--mode`, `--top-k`, `--rerank`, `--show-chunks`. All of it hangs behind `rag_core.pipeline.answer(question, config)` as a plain callable that a future service can wrap.

**Blocked by:** 04 (indexed corpus to retrieve from), 01 (interfaces/seams — already satisfied in practice).

**Status:** resolved

### 20 Oct 2026 — Resolution

Branch `feat/06-retrieval-answering`, merged to `milestone-1` (merge `11f915a`, code through `7b6d92f`). Built: `rag_core/llm.py` (`EndpointLLM`: OpenAI-compatible chat over OpenRouter, temperature 0 pinned, 429 exponential backoff — daily-quota 429s correctly never retried), `prompts.py` (numbered sources, mechanical `[n]`→rank citations via `citations()`, shared `INSUFFICIENCY_STATEMENT` used by both builder and detector, units+calculation rule, English), `retrieval.py` (`QdrantRetriever`: dense = one `query_points` on the `dense` named vector; hybrid = dense+sparse prefetch fused with `RrfQuery`, config `rrf_k`, reads through `store.alias` = `docs_active`), `reranker.py` (TEI-shaped `/rerank` client, `reranker.enabled` default **false**, --rerank forces the gate live), `pipeline.py` (`answer()` plain callable, `Answer` dataclass with timings, zero-sources → deterministic insufficiency without a request), `apps.cli ask` (--mode/--top-k/--rerank/--show-chunks, `last_answer.json`), judge config `minimax/minimax-m3.1-flash:free` (for 08), `configs/secrets.example.yaml` added.

Live acceptance evidence (results/ask/): user-named models — generation `nvidia/nemotron-3.5-super-vl:free`. **Cited answer live**: "What industry does AMCOR primarily operate in?" (financebench_id_01148) → answer citing **[6]** = rank 6, AMCOR_2023_10K served p30 ("Amcor is a global leader in developing and producing responsible packaging..."), `insufficient: false, citations: 1` (top-8 dense) — mechanical [n]→rank mapping live-proven, not just seam-proven. **Insufficiency escape live ×3** (AMCOR quick-ratio dense+hybrid, industry at top-4) — correct refusals when evidence isn't retrieved. Per-stage JSONL logs live (retrieve/generate/ask, doc/page ids). Hybrid RRF live (fusion-scaled scores; note: it pulled other filings' chunks into ranks 2-3 for an AMCOR question — a signal for 07's mode comparison). Deviations: 2 of 4 agent-side chat attempts hit upstream **502**s (NVIDIA completion failures) — non-429s are not retried per spec letter (future decision for 08's 74-question eval); live asks used per-call top-k 3/4/8 (all wired, config default stays 8).

Quota spend today (aggregated free tier, 50/day): ~44 — ingest acceptance 36, probes/live asks ~8. Embedding calls only for genuinely-new question texts (cached thereafter). Tests **170 → 258** (+88, all offline fakes), ruff clean. Ticket 07 (eval) is quota-blocked at 74 Questions × ≥2 modes ≈ 148+ requests — needs the 10-credit unlock (1000/day) or a staged multi-day run.

**Follow-up (same day): the 502 wrinkle fixed per ADR-0002** (`docs/adr/0002-transient-transport-failures-are-retried.md`) — burst-429 AND transient-upstream 5xx (408/425/500/502/503/504) now retry with the same exponential backoff on one shared `retries` budget; daily-quota 429 and client errors still raise immediately; the classification lives in one function (`rag_core.embeddings.should_retry`) consumed by both adapters. Tests 258 → **261**, ruff clean.

- [x] `pipeline.answer(question, config)` is exported and runnable as a plain callable (possible spec contract for future API wrap)
- [x] ask CLI returns a cited answer on a real Question; citations map to the numbered sources mechanically
- [x] `--show-chunks` prints every retrieved Chunk with rank, score, doc_name, served page, and a text snippet; `--mode dense|hybrid`, `--top-k`, `--rerank` all function
- [x] prompt enforces: numbered sources only, [n] citations, units + brief calculation for numeric Questions, insufficiency statement, English
- [x] temperature pinned at 0; rate-limit responses trigger configured retry/backoff instead of crashes
- [x] per-stage JSONL logs carry stage latency and retrieved doc/page ids
- [x] seam tests green on interface fakes: prompt assembly, citation mapping, insufficiency path, reranker gating by config, dense/hybrid mode switch
- [x] Spec: spec.md (this directory) — sections Implementation Decisions (generation/prompt), Testing Decisions (the seam)
