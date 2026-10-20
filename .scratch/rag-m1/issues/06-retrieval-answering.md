# 06: Retrieval + answering end-to-end (the ask path)

**What to build:** The first full answering path against the real index: the LLM adapter (an OpenAI-compatible chat endpoint resolved entirely from config/env — NVIDIA free tier by default — temperature 0, retry/backoff on rate-limit responses), the prompt construction (numbered sources, [n] Citation markers, units and a brief calculation stated for numeric Questions, explicit insufficiency statement when sources don't support an answer, English answers), the `Retriever` behind its interface with dense mode and hybrid mode (dense + sparse prefetch fused with RRF via the Query API), `reranker.enabled` gating the (implemented, TEI-shaped) `Reranker` which stays off by default, per-stage JSONL logs, and the ask CLI exposing `--mode`, `--top-k`, `--rerank`, `--show-chunks`. All of it hangs behind `rag_core.pipeline.answer(question, config)` as a plain callable that a future service can wrap.

**Blocked by:** 04 (indexed corpus to retrieve from), 01 (interfaces/seams — already satisfied in practice).

**Status:** claimed

### 20 Oct 2026 — claimed (orchestrator)

- User model overrides — both ids verified live on OpenRouter's catalog: **generation = `nvidia/nemotron-3.5-super-vl:free`** via OpenRouter (OpenAI-compatible chat; config-only swap per ADR-0001, replacing this ticket's NVIDIA-hosted default), and **ragas judge (ticket 08, wired into config now) = `minimax/minimax-m3.1-flash:free`**.
- Quota discipline: free tier caps 50 free-model requests/day *aggregated across free models*; ~36 already spent today on ingest — live acceptance for this ticket is limited to ≤4 chat requests.

- [ ] `pipeline.answer(question, config)` is exported and runnable as a plain callable (possible spec contract for future API wrap)
- [ ] ask CLI returns a cited answer on a real Question; citations map to the numbered sources mechanically
- [ ] `--show-chunks` prints every retrieved Chunk with rank, score, doc_name, served page, and a text snippet; `--mode dense|hybrid`, `--top-k`, `--rerank` all function
- [ ] prompt enforces: numbered sources only, [n] citations, units + brief calculation for numeric Questions, insufficiency statement, English
- [ ] temperature pinned at 0; rate-limit responses trigger configured retry/backoff instead of crashes
- [ ] per-stage JSONL logs carry stage latency and retrieved doc/page ids
- [ ] seam tests green on interface fakes: prompt assembly, citation mapping, insufficiency path, reranker gating by config, dense/hybrid mode switch
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions (generation/prompt), Testing Decisions (the seam)
