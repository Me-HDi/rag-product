# Model endpoints are provider-agnostic QA; milestone 1 starts local-TEI embeddings + NVIDIA-hosted chat

We externalized every model dependency (chat LLM, embeddings, reranker, ragas judge) behind small interfaces whose provider, base_url, model, dimensions, and key-env come only from config/env — no provider names appear in pipeline code, each embedding model owns exactly one Qdrant collection (`docs_<embedding-model>_v1`) behind the `docs_active` alias, and swapping providers is a config edit. Milestone 1 starts with embeddings served **locally** by TEI (BAAI/bge-m3, Docker, CPU/GPU-dependent) and the chat LLM **hosted** on NVIDIA's free-tier OpenAI-compatible endpoints (`integrate.api.nvidia.com`, key in `NVIDIA_API_KEY`), freeing a swappable path later (vLLM, Ollama, Mistral) without re-indexing unless the embedding model changes.

## Status

accepted

## Considered Options

- **Fully hosted (e.g., SiliconFlow for both chat and bge-m3)** — fastest loop, but couples the repo to one paid account and re-uploads public data needlessly; rejected.
- **Fully self-hosted (vLLM + TEI on this machine)** — free and private, but the available GPU is a GTX 1050 Ti (4 GB), which cannot serve a chat LLM with Q&A-worthy quality; rejected for milestone 1, kept as a supported path.
- **Chosen split (local embed / hosted chat)** — embeddings are the expensive-to-change dependency (they pin collections and re-indexing), so they anchor to a local, constant endpoint; chat quality matters most for eval and is cheap to change per request, so it rides a hosted free tier.

## Consequences

- `docker compose` runs an **active** TEI service for embeddings (deliberate deviation from the "Qdrant only, TEI commented out" sketch of the original spec), while TEI-reranker and vLLM containers stay commented out until used.
- Free-tier rate limits make temperature-0 retries/backoff and a `--limit` flag on eval runs part of the CLI surface, not optimizations.
- Ingest turnaround depends on local embedding throughput (minutes to ~an hour), accepted in exchange for endpoint stability.
