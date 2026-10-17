# Facts: providers & eval stack (researched 2026-10-17)

All facts below were re-verified against live sources today (unless marked *stale/community*). "Live-probed" = I hit the URL directly with no auth during this session and report what it returned.

---

## 1. NVIDIA NIM / build.nvidia.com free hosted API

### Base URL & routes
- Base URL is `https://integrate.api.nvidia.com` (OpenAI SDK-style usage appends `/v1`). The LLM API reference documents **`POST /v1/chat/completions`** at that URL: https://docs.api.nvidia.com/nim/reference/llm-apis
- **`POST /v1/embeddings` is also served** — live-probed today: returns `401 {"Header of type \`authorization\` was missing"}` (route exists, auth enforced), not 404.
- **`GET /v1/models` works and requires no auth** — live-probed today: returned 200 with a JSON `{"object":"list","data":[...]}` of **81 model IDs** currently serving there.
- Higher-level SDK docs (local NIM containers) live at https://docs.nvidia.com/nim/large-language-models/latest/get-started/index.html — that page tells you to "Try a Hosted Model … at build.nvidia.com" before deploying locally.

### API key & free tier today
- Keys are obtained at **build.nvidia.com** (join the free NVIDIA Developer Program, generate a key in the dashboard; apps pass it as `NVIDIA_API_KEY` / `NVIDIA_API_BASE_URL=https://integrate.api.nvidia.com`; source PR verified 2026-09-27): https://github.com/curib123/nextfisoftware-ai/pull/8
- Key strings commonly begin with `nvapi-` (ubiquitous in integrations, but **not stated verbatim** in the docs pages I fetched today — verify against the key UI when you sign up). Env-var usage cited: https://github.com/Rekin226/aquascope/issues/331
- **Free tier TODAY (live Digital FAQ YAML fetched from build.nvidia.com, 2026-10-17):**
  - "All models on build.nvidia.com are free to prototype with. Once you hit rate limits, see the Deploy section…"
  - "**The free tier runs on rate limits — up to 40 requests per minute (RPM) for most models, with no per-token billing.** Your personal rate limit is shown in the top-right of the dashboard."
  - Source (live YAML, JSON list of FAQ q/a): https://build.nvidia.com/api/runtime/content/help-center-faq.yaml
- **Credits/trial model (before/alongside the RPM regime):**
  - NVIDIA staff (Sept 2024): trial is "limited to 5,000 free API credits", **1,000 granted on sign-up**, more via profile → "Request More"; personal email + business email unlocks a free 90-day NVIDIA AI Enterprise license with +4,000 credits: https://forums.developer.nvidia.com/t/api-credits-for-build-nvidia-com/306633
  - Forum post (2026-08-07): developer with "initial 1,000 free credits now exhausted", frequent **429 "Too Many Requests"**: https://forums.developer.nvidia.com/t/request-additional-api-credits-rate-limit-increase-for-build-nvidia-com-free-tier/379569
  - July 2026 guide: "~1,000 inference credits the moment you join the free NVIDIA Developer Program. No credit card. (One credit ≈ one API call.) … A 40 requests-per-minute rate limit on the free tier": https://sidsaladi.substack.com/p/free-llm-api-nvidia-nim
  - So: treat it as *1,000-credit trial grant + 40 RPM*; NVIDIA publishes **no official quota page** (checked 2026-09/10): https://github.com/Rekin226/aquascope/issues/331
- **Legal constraints (Trial ToS, PDF)**: free use is "testing and evaluation only", **not production**; NVIDIA **records prompts & outputs** to improve its products — don't send confidential financial documents unless expressly permitted; "to use the API Service in production or … after you have used your available Credits" requires a separate subscription. Verified quotes read 2026-10-06/10: https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf
- **Model retirement is aggressive**: build.nvidia.com model pages post an end-of-life date; a retired ID answers HTTP 410 with the EOL timestamp (verified by probing ~190 IDs without a key on 2026-10-15): https://github.com/robhunter/agentdeals/pull/2797

### Which chat models exist NOW (live list, no auth)
Live-probed `GET https://integrate.api.nvidia.com/v1/models` (2026-10-17) returned 81 IDs; the chat-capable instruct models relevant to ~8k-token financial RAG include:

- `openai/gpt-oss-20b` — **131,072-token context** (`max_position_embeddings` in HF config.json): https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json — currently in the **free pool**: https://github.com/robhunter/agentdeals/pull/2797
- `google/gemma-4-31b-it` — free pool; **256K context** for medium Gemma 4 ("The small models feature a 128K context window, while the medium models support 256K", card): https://huggingface.co/google/gemma-4-31b-it/raw/main/README.md
- `deepseek-ai/deepseek-v4.1-flash` — free pool; HF card lists **context_window: 1M tokens**: https://huggingface.co/deepseek-ai/deepseek-v4.1-flash/raw/main/README.md
- `nvidia/nemotron-3-super-120b-a12b` (⚠️ NIM-hosted EOL **2026-10-19**) and `nvidia/nemotron-3-ultra-550b-a55b` (free pool, 550B MoE). Nemotron 3 reasoning is toggled via `chat_template_kwargs.enable_thinking` / `low_effort` (generic `reasoning_effort` does NOT map): https://github.com/RecursiveFunctions/HelloWord/issues/25
- `z-ai/glm-5.3-flash` (free) — GLM 5.3 `z-ai/glm-5.3` is EOL 2026-10-27/28, and **that date does not apply to glm-5.3-flash**; still, the GLM family churns fast: https://github.com/robhunter/agentdeals/pull/2797
- `nvidia/llama-3.1-nemotron-70b-instruct` — yes, this exact NVIDIA-branded variant **is still served** (in the live `/v1/models` list today = the endpoint itself).
- Also live: `nvidia/llama-3.1-nemotron-ultra-253b-v1`, `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-nano-3-30b-a3b`, `moonshotai/kimi-k2.6`, `writer/palmyra-fin-70b-32k` (finance-tuned, worth testing), `mistralai/mistral-7b-instruct-v0.3`.
- **NOT available anymore (retired 2026, ID → 410 Gone):** `meta/llama-3.3-70b-instruct`, `meta/llama-3.1-70b-instruct`, `meta/llama-3.1-8b-instruct` (retired 2026-08-26), `qwen/qwen2.5-coder-32b-instruct` and all listed Qwen 3 models (2026-07), `openai/gpt-oss-120b` (2026-09-03), `deepseek-ai/deepseek-v4-pro`/`v4-flash` (2026-08-07), `nvidia/llama-3.3-nemotron-super-49b-v1(.5)` (2026-08-26), `mistralai/mistral-large-3-675b-instruct-2512` (2026-07-23). Full retirement list verified 2026-10-16: https://github.com/robhunter/agentdeals/pull/2797
- Reference catalog REST docs for all currently-served model endpoints (chat + embeddings + rerank + legacy aliases): https://docs.api.nvidia.com/nim/reference/llm-apis

### Embeddings endpoint (for documentation only)
- Same base URL serves `/v1/embeddings` (route verified by probe above). **Current free embedding endpoint: `nvidia/nemotron-3-embed-1b`** (in live `/v1/models` list; flagged as Free Endpoint per https://github.com/robhunter/agentdeals/pull/2797).
- Other live embedding IDs: `nvidia/embed-qa-4`, `nvidia/llama-3.2-nv-embedqa-1b-v1`, `nvidia/nv-embedqa-mistral-7b-v2`, `snowflake/arctic-embed-l`, `nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1`. Rerank NIMs (e.g., `nvidia/llama-3.2-nemoretriever-500m-rerank-v2`) have reference entries but are not in the plain `/v1/models` list: https://docs.api.nvidia.com/nim/reference/llm-apis
- **`baai/bge-m3` hosted endpoint is RETIRED (2026-08-25)** — matches older `nvidia/nv-embedqa-e5-v5`, `nvidia/nv-embed-v1`, `baai/bge-m3` retirement: https://github.com/robhunter/agentdeals/pull/2797 . Newer/large hosted embedding NIMs use an **async invoke + status-polling API** rather than plain `/v1/embeddings` (see `baai-bge-m3-invoke` / `baai-bge-m3-statuspolling` reference pages): https://docs.api.nvidia.com/nim/reference/llm-apis

---

## 2. TEI serving BAAI/bge-m3 on Windows (GTX 1050 Ti = Pascal, CC 6.1)

### Image tags & Pascal support
- Current TEI is **1.9.x** (releases: v1.9.0 2026-02-17 … v1.9.4): https://github.com/huggingface/text-embeddings-inference/releases
- Image matrix from the README "Docker Images" table (tag suffix `-1.9`; x86_64): `cpu-1.9`, `cpu-arm64-1.9`, `turing-1.9` (experimental), `1.9` (Ampere 8.0), `86-1.9` (Ampere 8.6), `89-1.9` (Ada), `hopper-1.9`, `100-1.9`/`120-1.9`/`121-1.9` (Blackwell, experimental). **Volta is "NOT SUPPORTED" and there is no Pascal (CC 6.x) image at all** → for the GTX 1050 Ti you must use the **CPU image**. Source: https://github.com/huggingface/text-embeddings-inference#docker-images (main README).
- Manifest-existence check of the tags I recommend (live 2026-10-17 via ghcr.io registry API, all resolve): `cpu-latest`, `cpu-1.9`, `cpu-1.8.3`, `cpu-1.5`, `turing-1.9`, `turing-1.8.3`, `86-latest`, `latest`.
- GPU images additionally require the NVIDIA Container Toolkit and a driver compatible with CUDA ≥ 12.2: https://github.com/huggingface/text-embeddings-inference#docker
- Flash Attention is off by default on the Turing image (must opt in via `USE_FLASH_ATTENTION=True`) — moot for you (CPU image): https://github.com/huggingface/text-embeddings-inference#docker-images

### Routes
- REST routes per the published OpenAPI spec: **`/embed`, `/embed_sparse`, `/embed_all`, `/rerank`, `/predict`, `/similarity`, `/tokenize`, `/v1/embeddings` (OpenAI-compatible), `/health`, `/info`, `/metrics`, `/decode`** — spec lives at https://huggingface.github.io/text-embeddings-inference/openapi.json (Swagger UI: https://huggingface.github.io/text-embeddings-inference/); interactive `/docs` route on the server itself (README "API documentation").
- History: SPLADE pooling + OpenAI input-type compatibility in v1.1.0 (2024), **`/embed_sparse` route added v1.2.0** (`add /embed_sparse route`, PR #191), base64 `encoding_format` for the OpenAI API in v1.3.0, `--served-model-name` for OpenAI requests added v1.9.0: https://github.com/huggingface/text-embeddings-inference/releases

### Serving bge-m3 (this machine)
- Quickstart shape from the README (volume `-v $PWD/data:/data` avoids re-downloading weights; TEI's in-container default HF cache is `/data`; override with `--huggingface-hub-cache` or env `HUGGINGFACE_HUB_CACHE`; mTLS-free local setup; port mapping host→container `80`): https://github.com/huggingface/text-embeddings-inference#docker
- CLI flags available (from `text-embeddings-router --help` in README + docs): `--model-id`, `--revision`, `--pooling` ("If `pooling` is not set, parsed from the model `1_Pooling/config.json`"), `--dtype`, `--max-concurrent-requests` (default **512**), `--max-batch-tokens` (default **16384**), `--max-batch-requests`, `--max-client-batch-size`, `--auto-truncate`, `--hf-token`, `--hostname`, `--port`, `--huggingface-hub-cache`, `--payload-limit` (default 2 MB), `--api-key`, `--served-model-name`: https://huggingface.co/docs/text-embeddings-inference/en/cli_arguments
- **Dense bge-m3 works out of the box** (bge-m3 is an XLM-RoBERTa architecture → supported backends line: "Nomic, BERT, CamemBERT, XLM-RoBERTa models with absolute positions…"): https://huggingface.co/docs/text-embeddings-inference/en/supported_models — pooling for bge-m3 is **CLS** (`--pooling cls` sets it explicitly; otherwise TEI reads the model's own pooling config).
- **Sparse (lexical_weights) bge-m3 is NOT supported in released TEI**: the request (#141, open) and the PR that implements it (`--pooling m3_sparse`, #899) are both **still open as of Oct 2026**. PR body states: "Dense bge-m3 already works in TEI (`--pooling cls`)". `/embed_sparse` works for SPLADE-style models since v1.2.0 — not for bge-m3's trained sparse head today:
  - https://github.com/huggingface/text-embeddings-inference/issues/141
  - https://github.com/huggingface/text-embeddings-inference/pull/899
- Windows note: run the Linux x86_64 CPU image under Docker Desktop/WSL2; the official CPU *native* path in docs is Rust (`cargo install --path router -F mkl` + `text-embeddings-router --model-id … --port 8080`): https://huggingface.co/docs/text-embeddings-inference/local_cpu — Docker is the easier Windows route.

### CPU throughput of bge-m3 on TEI
- **No official CPU benchmark for bge-m3 is published** anywhere I could verify today. The repo's published benchmark charts are **GPU** (`BAAI/bge-base-en-v1.5` on an A10): https://github.com/huggingface/text-embeddings-inference#benchmark — and the CPU support prose has performance notes only for Qwen3-embedding CPU enablement/MKL fixes (v1.7.x–v1.8.2 release notes): https://github.com/huggingface/text-embeddings-inference/releases
- Unverified expectation (community folklore, old anecdote: https://github.com/huggingface/text-embeddings-inference/issues/31): a 568M-param XLM-RoBERTa on a modern multi-core x86 CPU with TEI's MKL-optimized candle backend should land in the low-tens of ~512-token embeddings/sec with batching. Treat as a hypothesis — measure locally with TEI's own Prometheus metrics (`/metrics`) on your index corpus.

---

## 3. FastEmbed BM25 + qdrant-client Query API

### fastembed: "Qdrant/bm25"
- **Yes, the sparse model name is `Qdrant/bm25`.** In the source it is registered with **`requires_idf=True`** and a docstring warning: "This model is expected to be used with `modifier=\"idf\"` in the sparse vector index of Qdrant": https://raw.githubusercontent.com/qdrant/fastembed/main/fastembed/sparse/bm25.py
- Current fastembed version (PyPI, live): **0.9.0**, `requires-python >=3.10`, adds `py-rust-stemmers` (BM25 snowball stemming), no HF token needed for the public `Qdrant/bm25` repo (source `hf="Qdrant/bm25"`, license apache-2.0): https://pypi.org/pypi/fastembed/json
- One canonical snippet (from the model card, Apache-2.0):
  ```python
  from fastembed import SparseTextEmbedding

  model = SparseTextEmbedding(model_name="Qdrant/bm25")
  embeddings = list(model.embed(documents))
  # SparseEmbedding(indices=array([171321964, ...]), values=array([1.674..., ...]))
  ```
  https://huggingface.co/Qdrant/bm25 (raw README used)
- The same import shape is documented on PyPI ("Sparse text embeddings" section): https://pypi.org/project/fastembed/
- Qdrant side: the sparse index must be created with **`modifier=models.Modifier.IDF`** (client enum: `NONE`/`IDF`, "inverse document frequency, based on statistics of the collection"): https://raw.githubusercontent.com/qdrant/qdrant-client/master/qdrant_client/http/models/models.py and https://qdrant.tech/documentation/concepts/indexing/?q=modifier#idf-modifier

### qdrant-client: hybrid prefetch query
- Current client version (PyPI, live): **1.19.1** (`requires-python >=3.10`): https://pypi.org/pypi/qdrant-client/json
- The Universal Query API with nested `prefetch` shipped in client **v1.10.0** (release notes: "* Universal query API — https://qdrant.tech/documentation/concepts/search/#query-api"): https://github.com/qdrant/qdrant-client/releases
- Canonical snippet from the current hybrid-queries docs page (alive and rendering today):
  ```python
  from qdrant_client import QdrantClient, models

  client = QdrantClient(url="http://localhost:6333")
  client.query_points(
      collection_name="{collection_name}",
      prefetch=[
          models.Prefetch(
              query=models.SparseVector(indices=[1, 42], values=[0.22, 0.8]),
              using="sparse",
              limit=20,
          ),
          models.Prefetch(
              query=[0.01, 0.45, 0.67],  # dense vector
              using="dense",
              limit=20,
          ),
      ],
      query=models.RrfQuery(rrf=models.Rrf()),
      limit=10,
  )
  ```
  https://qdrant.tech/documentation/concepts/hybrid-queries/
- **`models.Fusion.RRF` still exists** in client 1.19.1's generated models (`class Fusion(str, Enum): RRF = "rrf"; DBSF = "dbsf"`, plus `FusionQuery`), but the **docs-canonical form is now the typed `models.RrfQuery(rrf=models.Rrf())`** (Rrf supports `k` and per-prefetch `weights`).

### Correction on `points.CollectionNamedVectors`
- **There is no `points.CollectionNamedVectors` class in qdrant-client 1.19.1.** Verified: `qdrant_client/__init__.py` exports only `QdrantClient`/`AsyncQdrantClient`, `models` package has zero `CollectionNamedVectors`/`NamedVectorsConfig` definitions, and the bundled protobuf has `NamedVectors`/`NamedVectorsOutput` (point payload), not a collection-config type:
  - https://raw.githubusercontent.com/qdrant/qdrant-client/master/qdrant_client/__init__.py
  - https://raw.githubusercontent.com/qdrant/qdrant-client/master/qdrant_client/http/models/models.py
  - https://raw.githubusercontent.com/qdrant/qdrant-client/master/qdrant_client/proto/points.proto
- Named-vector collections are configured with **dict-based configs**: `client.create_collection(collection_name=..., vectors_config={"dense": models.VectorParams(...)}, sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})` — collections docs (server-rendered today): https://qdrant.tech/documentation/concepts/collections/ plus the hybrid-query page's `using=` per named vector.
- Recent breaking changes: grep of release notes v1.14–v1.19.1 turns up **no breaking API changes** to `query_points`/nest syntax (only behavioral fix "#1402 - match core's MMR tie-breaking"): https://github.com/qdrant/qdrant-client/releases

---

## 4. ragas (eval library)

### Version & compatibility
- Latest stable on PyPI (live): **ragas 0.4.3**, `requires-python >=3.9`; dependencies: `numpy>=1.21.0,<3.0.0`, **`datasets>=4.0.0`**, `pydantic>=2.0.0`, `openai>=1.0.0`, `instructor`, `tiktoken`, plus **unpinned** `langchain`, `langchain-core`, `langchain-community`, `langchain_openai` (pip resolves freely): https://pypi.org/pypi/ragas/json and https://raw.githubusercontent.com/vibrantlabsai/ragas/main/pyproject.toml (repo moved to vibrantlabsai/ragas; docs at https://docs.ragas.io)

### LLM plugging
- **`LangchainLLMWrapper` still exists** (`ragas/llms/base.py`) and accepts any `langchain_core.language_models.BaseLanguageModel` — so `ChatOpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=..., temperature=0)` wraps fine — **but it emits a DeprecationWarning** ("will be removed in a future version; Use llm_factory instead"): https://raw.githubusercontent.com/vibrantlabsai/ragas/main/src/ragas/llms/base.py
- **New recommended path (0.4.x "collections"-based API):**
  ```python
  from openai import AsyncOpenAI
  from ragas.llms import llm_factory
  from ragas.metrics.collections import Faithfulness

  client = AsyncOpenAI(
      base_url="https://integrate.api.nvidia.com/v1",
      api_key="<nvapi-key>",
  )
  llm = llm_factory("google/gemma-4-31b-it", client=client)  # instructor adapter, provider "openai"
  scorer = Faithfulness(llm=llm)
  result = await scorer.ascore(user_input=..., response=..., retrieved_contexts=[...])
  ```
  Signature: `llm_factory(model, provider="openai", client=None, adapter="auto", cache=None, mode=None, **kwargs)` — takes a pre-initialized `OpenAI`/`AsyncOpenAI` client, so **custom `base_url` endpoints plug straight in**: https://raw.githubusercontent.com/vibrantlabsai/ragas/main/src/ragas/llms/base.py ; metric example: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/ (raw: https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/concepts/metrics/available_metrics/faithfulness.md)
- ⚠️ Legacy API status: `from ragas.metrics import Faithfulness` + `SingleTurnSample` ("legacy metrics API") is **"deprecated in 0.4 and will be removed in 1.0"** — new code should use `ragas.metrics.collections.*`: https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/concepts/metrics/available_metrics/faithfulness.md

### Which metrics need an embeddings object
- **LLM-only (all we need):**
  - `Faithfulness` — claims extracted from response, verified against `retrieved_contexts` (LLM only): https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/concepts/metrics/available_metrics/faithfulness.md
  - `ContextPrecision` — "evaluates whether retrieved contexts are useful for answering a question **by comparing each context against a reference answer**. Use this when you have a reference answer available." (LLM only): https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/concepts/metrics/available_metrics/context_precision.md
  - `ContextRecall` — reference-based ("uses `reference` as a proxy to `reference_contexts`"; claims from reference attributed to retrieved context) — LLM only: https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/concepts/metrics/available_metrics/context_recall.md
- **REQUIRES embeddings:** `Answer Relevancy` (cosine similarity between response-derived questions and user input), `SemanticSimilarity`, answer-related multi-modal metrics — these take an embeddings object in addition to the LLM: https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/concepts/metrics/available_metrics/answer_relevance.md

### Pin hazards when adding ragas==0.4.3 to a project with langchain-openai / qdrant-client / docling
- **`datasets>=4.0.0` is now mandatory** — a project that previously held `datasets` at 3.x will be dragged to 4.x (breaking-change surface: pyarrow>=24, fsspec<=2026.7.0 pins upstream): https://pypi.org/pypi/ragas/json
- **langchain stack is unpinned** by ragas → pip will pull `langchain`, `langchain-community`, `langchain-openai` freely; current `langchain-openai` is 1.7.2 (needs `langchain-core<2,>=1.6.10`, `openai>=2.45`, python ≥3.10) — compatible, but it means ragas effectively sets your **python floor at 3.10** even though ragas itself allows 3.9: https://pypi.org/pypi/langchain-openai/json
- `pydantic>=2` (ragas) vs qdrant-client 1.19.1 (`pydantic>=1.10.8, !=2.0.*, !=2.1.*, !=2.2.0`) — no conflict: https://pypi.org/pypi/qdrant-client/json
- `openai>=1.0.0` (ragas) is older-floor than langchain-openai's `openai>=2.45` — no conflict, but you'll ride openai 2.x.
- `instructor` is a direct dep (used by `llm_factory`/instructor adapter) — this is the runtime for structured judge output over NVIDIA's endpoint.
- `docling` pulls torch/transformers — none of ragas' core deps overlap with those pins (torch-heavy extras like `sentence-transformers` are only in the `[all]` extra, which you don't need for LLM-only metrics): https://raw.githubusercontent.com/vibrantlabsai/ragas/main/pyproject.toml

---

## Decidable defaults

| Decision | Default | Driving reason |
|---|---|---|
| NVIDIA chat model ID for serving (tool-free Q&A over financial text, ~8k retrieved tokens/call) | **`openai/gpt-oss-20b`** (fallback: `google/gemma-4-31b-it`). Alternate stronger-but-slower judge: `deepseek-ai/deepseek-v4.1-flash` | Free pool + 131k context + live-probed availability; llama-3.3-70b/3.1-70b, qwen2.5 and mistral NIMs are retired (410). Gemma 4 31B = 256k dense fallback; DeepSeek v4.1-flash = 1M context. Watch EOL banners on every model page (following 410 pattern). |
| Judge model ID (ragas faithfulness / context metrics) | **`google/gemma-4-31b-it`** (or the same `gpt-oss-20b` to halve the number of served IDs) | Free, dense 31B judge, 256k context, temperature-0 LLM-as-judge survives via `llm_factory` + `AsyncOpenAI(base_url=…)`. |
| Which LLM wrapper in ragas | **`llm_factory` + `ragas.metrics.collections` classes; do NOT build on `LangchainLLMWrapper`** | Wrapper is deprecated-with-warning in 0.4.x and slated for removal; factory natively takes an `AsyncOpenAI` client with custom `base_url`. |
| TEI image tag + run command for this machine (Pascal 6.1 GPU, 4 GB VRAM, 32 GB RAM) | **`ghcr.io/huggingface/text-embeddings-inference:cpu-1.9`** (no CUDA image supports CC 6.1 — Volta/CC 7.0 is even listed NOT SUPPORTED) | 
```docker run --rm -p 8081:80 -v C:/Users/mehdi/tei-cache:/data --pull always ghcr.io/huggingface/text-embeddings-inference:cpu-1.9 --model-id BAAI/bge-m3 --pooling cls --auto-truncate --max-batch-tokens 8192 --port 80```
 (dense CLS pooling native to bge-m3; default `--max-batch-tokens 16384` also fine on 32 GB RAM; do **not** plan on `/embed_sparse` for bge-m3 — PR #899 still open. |
| fastembed: BM25 sparse | **`fastembed==0.9.0`**, `SparseTextEmbedding(model_name="Qdrant/bm25")`; create the Qdrant sparse index with `modifier=models.Modifier.IDF`; no HF token needed (public repo) | Verified in bm25.py source (`requires_idf=True`) + model card snippet. |
| qdrant-client | **`qdrant-client==1.19.1`** (min: 1.10.0 for `query_points`) | Current; no breaking changes in 1.14–1.19; use `models.RrfQuery(rrf=models.Rrf())` (docs-canonical) or legacy `models.Fusion.RRF` (still valid). |
| ragas pin | **`ragas==0.4.3`** | Newest stable; pin it because its unbounded `langchain*` deps and `datasets>=4.0.0` requirement can silently re-resolve your tree; collections API is the supported surface going forward (legacy API removed in 1.0). |
