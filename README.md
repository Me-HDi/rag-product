# rag-product — milestone 1: CLI-first RAG baseline over FinanceBench

A retrieval-augmented QA system over SEC filings (FinanceBench questions), built as a THIN
end-to-end slice whose retrieval and answer quality can be measured deterministically: 20
Filings (the greedy top-20 doc-selection list, covering 74 of the open set's 150 Questions)
parsed, chunked, and indexed into one Qdrant collection per embedding model behind the
`docs_active` alias; retrieval and answering through three small CLIs; numeric questions
answer with units and a brief calculation; a deterministic retrieval metric suite plus one
judged Answer Verdict per answered row (`correct`, `incorrect`, or `refusal`) over the
config's own judge endpoint; the dense-mode eval run is marked as the official baseline-to-beat
only when an operator runs it with `--mark-baseline`. Every model
dependency (chat LLM, embeddings, reranker, judge) sits behind a small interface whose
provider, base_url, model, and key come only from config/env — no provider names in pipeline
code, so "change an endpoint" is an edit, not a refactor (ADR-0001). The active endpoints are
hosted free-tier OpenAI-compatible routes (one OpenRouter key serves all three model blocks);
local TEI remains composed as the embeddings fallback (ADR-0003).

The milestone's measured baseline: filing-level retrieval is near-ceiling (filing hit 97.3%),
page-level is not (any gold page hit 39.2%) — and every page metric is gated behind the
gold-page-offset probe until a human confirms the committed verdict `served = gold + 1`.

## Project layout

```
rag_core/          the package: all pipeline logic, zero provider names
  config.py        base + overlay deep-merge, secrets-last, api-key resolution
  data.py          FinanceBench question-data fetcher (two JSONLs, missing-only)
  selection.py     greedy doc-selection derivation; writes configs/docs_20.txt + data/eval_set.json
  parsing.py       PDF fetch (missing-only), Docling parse through data/parse_cache/
  chunking.py      Docling HybridChunker tokenized against the ACTIVE embedding model
  embeddings.py    OpenAI-compatible embeddings adapter + endpoint probe + dense-vector cache
  ingest.py        deterministic-id upsert, stale prune, alias publish
  retrieval.py     the Retriever: dense, or hybrid dense+sparse RRF over the docs_active alias
  reranker.py      TEI /rerank client (implemented, OFF by default)
  llm.py           chat adapter (OpenAI-compatible, temperature pinned at 0, ADR-0002 retries)
  prompts.py       numbered sources, [n] citations, numeric + insufficiency rules (pure functions)
  pipeline.py      answer(question, config): retrieve → (rerank) → prompt → generate → artifacts
  eval.py          the eval runner: resumable ledger, type-broken summary, baseline marking
  eval_summary.py  the summary dict's judged block and its CSV/console renderers
  reporting.py     the per-Question report: ledger x judge-file join, rebuilt every round
  judging.py       the judged Answer Verdict pass (correct / incorrect / refusal per row) + the judge client over eval.judge_llm ONLY
  page_offset.py   the gold-page-offset probe logic
  interfaces.py    LLM / Embeddings / Retriever / Reranker seams (the only provider seams)
  logging_setup.py structured per-stage JSONL logs
  base.yaml        the packaged base config (see Config reference)
apps/
  worker/__main__.py   select | parse | ingest | alias | digest   (corpus management)
  cli/__main__.py      ask                                       (questioning over the live corpus)
  eval/__main__.py     run                                       (eval runs)
configs/
  default.yaml     the ACTIVE named overlay (authoritative on what is hosted)
  docs_20.txt      the committed 20-Filing doc-selection list
  secrets.example.yaml   template shape for configs/secrets.yaml (git-ignored, never committed)
results/          run artifacts (per-directory listing under Data lifecycle)
tests/            pytest suite (400 tests, offline)
docs/adr/         0001 provider-agnostic endpoints · 0002 retry policy · 0003 embeddings supersedence · 0004 answer-level judged metrics (superseded by 0006) · 0005 contextual chunk headers · 0006 Answer Verdict replaces the claim-level suite
```

Data-boundary note: `data/` (FinanceBench JSONLs, PDFs, caches, `eval_set.json`) is
git-ignored — it is derived runtime storage; `configs/docs_20.txt` and the `results/`
artifacts are the committed provenance.

## Quickstart (land mines first)

Requires Python >= 3.13 (uv-managed) and Docker.

```bash
uv sync                                          # builds .venv from the lockfile

# local secrets, one OpenRouter key covers all three blocks with the active config;
# also fine with three different providers (each block resolves its own key)
cp configs/secrets.example.yaml configs/secrets.yaml   # Windows: Copy-Item
#   then fill in: embeddings.api_key, serving.llm.api_key, eval.judge_llm.api_key
#   configs/secrets.yaml is git-ignored and must never be committed

docker compose up -d                             # Qdrant + TEI
uv run python -m apps.worker select              # data/ + configs/docs_20.txt (prints covered 74/150)
uv run python -m apps.worker ingest --config default
uv run python -m apps.worker digest --config default     # BEFORE trusting any page metric
uv run python -m apps.cli ask "Is CVS Health a capital-intensive business based on FY2022 data?" --show-chunks
uv run python -m apps.eval run --mode dense
```

What actually must run, and why:

- **Qdrant is the required container** for the active config: vectors live there, including
  the client-side BM25 sparse index. Check `GET http://localhost:6333/readyz` before ingest.
- **TEI starts too, but the active overlay does not consult it.** `configs/default.yaml`
  embeds through the hosted OpenRouter route, which needs no container. TEI is the composed
  LOCAL FALLBACK position (`src/rag_core/base.yaml` defaults to `localhost:8081/v1`) — it is
  consulted only when a config overlay points embeddings back at localhost. First boot
  downloads the BAAI/bge-m3 weights (~2.3 GB) into its volume — allow 15–30 min, then
  `GET http://localhost:8081/health`. Chat and the judged pass (through `eval.judge_llm`) are NEVER containers here.
- **Order matters**: `select` derives the doc-selection list and eval set; `ingest` boots
  against the ACTIVE embedding endpoint (it probes the served vector length against the
  configured dimensions BEFORE creating anything — a mismatch fails the run there); `digest`
  must be confirmed by a human before page metrics mean anything; `eval` bills API requests
  per row (see Measurement praxis for the free-quota pacing).

## Command reference

All commands run as `uv run python -m apps.<name> ...` from the repo root. Every flag below
is verified against the app's argparse definition.

### apps.worker — corpus management

| subcommand | flag | default | effect |
|---|---|---|---|
| `select` | `--config` | `default` | Named config layered over the base config. Fetches the two FinanceBench question JSONLs into git-ignored `data/` (missing-files only), derives the greedy 20-Filing doc-selection list, writes `configs/docs_20.txt` + `data/eval_set.json`, prints `covered 74/150`. |
| `parse` | `--config` | `default` | Fetch each listed Filing PDF (missing-only), parse through the parse cache (hits show `cached: true` in the parse stage logs), chunk with the HybridChunker tokenized against the ACTIVE embedding model, write results under `results/parse-chunk/`. |
|  | `--limit N` | none | Parse+chunk only the FIRST N Filings in playlist order. |
| `ingest` | `--config` | `default` | PDFs → parse cache → chunks → dense+sparse upsert with deterministic uuid5 point ids into `docs_<embedding-model>_v1`. Boot-checks the endpoint (probe) first. A FULL list run additionally prunes points of Filings no longer on the list AND publishes the `docs_active` alias. |
|  | `--limit N` | none (full list) | First-N slice: NEVER prunes, never re-points the alias. |
|  | `--prune` | false | Explicit intent to shrink: with `--limit N`, delete every point whose Filing is outside the first N. Never re-points `docs_active`. |
| `alias` | `--config` | `default` | With a collection: atomically re-point the alias — reads follow immediately, no re-ingest. Without: print the current target (`docs_active -> <collection>`). |
|  | `--collection NAME` | none (print mode) | Target collection. |
| `digest` | `--config` | `default` | The gold-page-offset probe: deterministic sample printed gold evidence beside parsed pages, per-Question + overall verdict, `results/page-offset/digest.md`. NEVER auto-switches the offset — the verdict is a human gate. |
|  | `--sample-size N` | 10 | How many Questions the probe samples (cached pool sorted by financebench_id, strided evenly; at least one gold-page-0 Question guaranteed in the sample). |
|  | `--results-dir` | `results/page-offset` | Where `digest.md` + stage logs land. |

Ingest exits 0 normally and 1 only when Filings fail (fetch/parse errors are listed in the
terminal summary). The idempotency contract is verifiable from the ledger: the final two
full-list runs in `results/ingest/run_counts.jsonl` show 10,034 points then a rerun with
`points_added: 0` (same `chunk_count`, `alias_previous` recorded on the rerun).

```bash
uv run python -m apps.worker ingest --config default          # full list, then rerun it — second run adds 0 points
uv run python -m apps.worker alias --config default           # print: docs_active -> docs_nvidia_nemotron_3_embed_1b_free_v1
```

### apps.cli — asking

| subcommand | flag | default | effect |
|---|---|---|---|
| `ask <question>` | (positional, quoted) | — | One call end-to-end: retrieve against `docs_active` → (optional rerank) → numbered-sources prompt → cited answer, printed. Stage logs + `results/ask/last_answer.json` land per run. |
|  | `--config` | `default` | Named config name. |
|  | `--mode dense\|hybrid` | `dense` | Retrieval mode: dense single-vector, or hybrid dense+sparse prefetched and fused with RRF on the same call. |
|  | `--top-k N` | none (config `retrieval.top_k`) | Override retrieval top-k for THIS call — trade precision for recall while investigating. |
|  | `--rerank` | false | Force the rerank stage ON for THIS call. Otherwise `reranker.enabled` decides (currently false: the baseline never reranks). |
|  | `--show-chunks` | false | Print every retrieved Chunk — `rank | score | doc_name | served page | snippet` — so retrieval is diagnosed before the model. |

```bash
uv run python -m apps.cli ask "Is CVS Health a capital-intensive business based on FY2022 data?" --mode hybrid --show-chunks
```

### apps.eval — evaluation runs

| subcommand | flag | default | effect |
|---|---|---|---|
| `run` | `--config` | `default` | The config the run records everywhere (artifacts are per-(config, mode)). |
|  | `--mode dense\|hybrid\|both` | `dense` | Retrieval mode for the run; `both` runs each against the same Questions. |
|  | `--limit N` | none | Cap the Question count — head of the stable id order, deterministic, never random. |
|  | `--ids-file PATH` | none | Committed id list (one financebench_id per line, `#` comments); its order is the run order. Use it for paced passes (day samples). |
|  | `--mark-baseline` | false | After the run, write `results/eval/baseline.json` marking THIS run's artifacts as the official baseline-to-beat. |
|  | `--judge none\|dense\|hybrid\|both` | `both` | Which answered modes get the judged Answer Verdict pass (one `correct` / `incorrect` / `refusal` per row) after their answer pass, over the config's OWN `eval.judge_llm` endpoint; appends a resumable per-(config, mode) judge sidecar CSV. `none` keeps the round deterministic-only (zero judge calls, no `judge` block in the summary, every report verdict `n-a`), `dense` / `hybrid` narrow the judged spend. A daily-quota 429 stops cleanly (exit stays 0); other transport failures exit non-zero. |
|  | `--results-dir` | `results/eval` | Artifact directory. |

Exit codes: 0 on a normal stop AND on the clean daily-quota 429 stop (rows + resume state
kept); 1 when a transport failure the backoff could not absorb ends an answer or judged pass.

```bash
uv run python -m apps.eval run --config default --mode dense --mark-baseline
```

## Config reference

Load order (`rag_core.config.load_config`): the packaged `src/rag_core/base.yaml` is the
default surface; a named overlay `configs/<name>.yaml` (default: `configs/default.yaml`)
deep-merges on top — nested dicts MERGE, scalars and lists REPLACE; then the local
git-ignored `configs/secrets.yaml` is merged LAST (raw `api_key` values win over the
`api_key_env` indirection, which is also supported: a block may name an env var instead).
A missing overlay file is not an error — the base config alone satisfies a config name.

What is ACTIVE is what `configs/default.yaml` says: the paragraphs below show
`base → active` where the overlay moves a position. ADR-0003 records the supersedence that
moved embeddings from the local-TEI anchor (base pose) to the hosted free route.

### `serving.llm` — the chat endpoint (always hosted)

| option | base → active | effect |
|---|---|---|
| `provider` | `openai` | OpenAI-compatible chat/completions protocol. |
| `base_url` | `null` → `https://openrouter.ai/api/v1` | The endpoint. Swappable per ADR-0001. |
| `model` | `null` → `nvidia/nemotron-3.5-super-vl:free` | The chat model id as the endpoint names it. |
| `api_key_env` | `null` (key arrives LAST from `configs/secrets.yaml` as `serving.llm.api_key`) | Or set to an env var name for key indirection. |
| `temperature` | `0` | PINNED at the adapter level — the adapter sends 0 regardless of any overlay value. |
| `retries` | `3` | Burst-429 + transient-5xx retry attempts with exponential backoff (ADR-0002). |
| `timeout` | `60` | Seconds per chat request. |

### `embeddings` — the embedding endpoint (active: hosted; fallback: local TEI)

| option | base → active | effect |
|---|---|---|
| `provider` | `openai` | OpenAI-compatible embeddings protocol. |
| `base_url` | `http://localhost:8081` → `https://openrouter.ai/api/v1` | Base pose is TEI (compose port 8081, OpenAI-compatible `/v1/embeddings`); active rides the hosted route. |
| `model` | `BAAI/bge-m3` → `nvidia/nemotron-3-embed-1b:free` | The embedding model. Naming it is what names the collection. |
| `dimensions` | `1024` → `2048` | The collection's `dense` vector size. The model's NATIVE size — `send_dimensions` must stay false below. |
| `send_dimensions` | `false` | NEVER send a `dimensions` request parameter (this model rejects a reduced-dims request). Size the collection config-side and let the endpoint serve its native size. |
| `api_key_env` | `null` (key from `configs/secrets.yaml` as `embeddings.api_key`) | Literal key wins over env indirection, secrets merge last. |
| `batch_size` | `16` → `256` | Texts per embeddings request. 256 is the live endpoint's documented hard maximum (verified in-repo 2026-10-19: >256 inputs → HTTP 400 "input count exceeds maximum allowed batch size; maximum of 256"). Re-verify when the endpoint/model changes. |
| `retries` | `5` | 429 + transient-5xx backoff attempts (free tier rate-limits). |
| `cache_path` | `null` → `data/embed_cache.jsonl` | Persistent dense-vector cache over the transport: ingest replays stored vectors instead of re-billing (keyed by model id + text; see Data lifecycle). |
| `tokenizer` | `null` → `nvidia/Nemotron-3-Embed-1B-BF16` | The chunker's tokenizer spec; null = the embedding model name. Chunk token counts only set chunk SIZE. |
| `chunk_max_tokens` | `512` → `1024` | The chunker's per-chunk token budget (the HybridChunker's `max_tokens`). Chunk token counts only set chunk SIZE — changing it applies on the next re-ingest; chunks stay far under the active model's 4096-token input limit. |
| `sparse.model` | `Qdrant/bm25` | Client-side BM25 via FastEmbed (hosted endpoints serve no sparse route). |
| `sparse.requires_idf` | `true` | Create the sparse index WITH the IDF modifier (BM25 scores expect it). |

The `ingest` probe (`embeddings.probe_endpoint`) embeds two sample texts and asserts the
served vector length against `dimensions` before anything is created — a model/endpoint
mismatch fails the run at boot, before a point exists.

### `store` — the Qdrant

| option | default | effect |
|---|---|---|
| `url` | `http://localhost:6333` | REST URL (`6344` is the gRPC port compose also maps). |
| `alias` | `docs_active` | The read path. Collections live under model-tagged names; the alias decides which one reads hit. |
| `upsert_batch_size` | `64` | Points per upsert call. |

### `retrieval`

| option | default | effect |
|---|---|---|
| `top_k` | `8` | Chunks requested densely per call (the CLI `--top-k` overrides per call). |
| `prefetch_multiplier` | `4` | Hybrid prefetch limits = top_k × 4 per named vector. |
| `rrf_k` | `60` | The RRF fusion constant sent as `{"rrf": {"k": 60}}`. |

### `reranker` — implemented, OFF by default

| option | default | effect |
|---|---|---|
| `enabled` | `false` | The gate. Reranking never quietly enters the baseline; a CLI `--rerank` can still force ONE call. |
| `base_url` | `http://localhost:8081` | A TEI serving the reranker model (compose service commented, port 8082). |
| `model` | `BAAI/bge-reranker-v2-m3` | The image must boot this model; the `/rerank` route sends no model key. |
| `timeout` | `60` | Seconds per rerank request. |

### `parsing` — Docling, born-digital filings

| option | default | effect |
|---|---|---|
| `ocr` | `false` | The embedded text layer of SEC filings is exact; OCR adds hours, not text. |
| `table_mode` | `accurate` | TableFormer mode: tables carry the benchmark's gold numbers. |
| `num_threads` | `12` | Logical cores on the authoring box (`os.cpu_count()`); parse is CPU-bound — overlay per machine. |

### `eval.judge_llm` — the judged pass, its OWN block (never `serving.llm`)

| option | base → active | effect |
|---|---|---|
| `provider` / `base_url` / `model` | `openai` / `null` / `null` → `https://openrouter.ai/api/v1` / `cohere/north-mini-code:free` | The judge endpoint. Judging is decoupled from answering by construction. |
| `api_key_env` | `null` (key from `configs/secrets.yaml` as `eval.judge_llm.api_key`) | Same resolution rules as every block. |
| `temperature` | `0` | PINNED (ragas's own default is 0.01; the judge never rides it). |
| `retries` | `3` | ADR-0002 backoff on the judge transport. |
| `timeout` | `60` → `90` | Seconds per judge request (raised in the overlay). |
| `max_tokens` | `4096` → `8192` | The judge's own generation cap (ragas's library default is 1024, which truncates the structured JSON on real 10-K contexts). Raised 4096→8192 after a documented finding (2026-10-28): the cohere judge REASONS on large judge prompts and burns the whole cap on its reasoning trace (`finish_reason='length'`, content `None` → judge-error rows); 8192 gives the JSON headroom after the trace. Re-probe one parked row before spending a window (if the judge 400s on 8192, revert to 4096). |

`eval.embeddings` — present but UNUSED: the verdict pass reads the stored answer and gold answer as text, never retrieved contexts.
`eval.limit` — a null cap position in base; run caps are set per run with the CLI `--limit`
flag (the runner does not read the config key).

### `gold_page_offset` — the page metric gate

`1` — additive: gold page (0-indexed, as FinanceBench publishes) → served page (1-indexed,
from Docling provenance). NEVER assumed: it is under probe by `apps.worker digest`, and the
committed verdict in `results/page-offset/digest.md` is `served = gold + 1` — confirmed by a
human before any page metric is trusted (see Measurement praxis).

### `numeric_tolerance`

`0.01` — relative tolerance (1%) for numeric match: numbers extracted from the answer and
the gold answer are compared under this tolerance after extraction normalizes thousands
separators, currency symbols, scale suffixes and percent flags — so "$23 billion" and
"$0.023 trillion" are the same number, not a mismatch. A row where either side carries no
comparable number scores n-a (51 of 74 in the baseline).

## Provider swap recipes

The contract (ADR-0001): provider, base_url, model, key, and dims come only from
config/env — NO pipeline code carries provider names; swapping an endpoint is a config edit.
The simple rule for any OpenAI-compatible route: `http(s)://<host>[:port]/v1` + the model id
the route serves, plus the key.

Swap targets — decide FIRST which block moves:

- `serving.llm` — answers change, embeddings do not. Nothing re-indexes; the judge is
  untouched (its own block).
- `eval.judge_llm` — only the judged pass for that config's rows is affected (the Answer Verdicts and the three rates); answers and the Baseline stand.
- `embeddings` — the ONE expensive change: it redefines the collection (next section).

(a) **A different hosted OpenAI-compatible route.** Edit ONLY `base_url`, `model` and the
block's key inside `configs/secrets.yaml`, per block. The active overlay is itself a worked
example: all three blocks on `https://openrouter.ai/api/v1` (`nvidia/nemotron-3.5-super-vl:free`
for chat, `nvidia/nemotron-3-embed-1b:free` for embeddings, `cohere/north-mini-code:free` as
judge), one key in `configs/secrets.yaml`.
Judge-swap caution (documented findings from ticket 08, kept brief here): the judge model
MUST complete the structured-JSON budget — retired models 404 loudly (resumable clean stop),
REASONING models deterministically overflow the judge's structured-JSON budget even at high
`max_tokens` (unfit as judges), and saturated shared pools stall rows with upstream 429s.

(b) **Ollama cloud.** It exposes an OpenAI-compatible route — point the block's
`base_url` at it, name the route's model id, and keep the `temperature: 0` pin and the
`retries` shoulders (rate limits are their idea too).

(c) **Mistral (openai-compatible route).** Same shape: `base_url: https://api.mistral.ai/v1`
(or the platform's documented route), its model id, its key. No code path changes.

(d) **Local Ollama.** `base_url: http://localhost:11434/v1`, the local model id, plus its
comments about rate: keep `retries` as the burst shoulder.

(e) **Local vLLM (compose-commented) or LM Studio.** The compose keeps vLLM
commented-OUT ON PURPOSE: this development machine's GPU (GTX 1050 Ti, 4 GB, Pascal
compute 6.1) cannot serve a Q&A-quality chat LLM — its compose comment says so; the recipe
is still the documented shape: uncomment the compose service where a capable GPU exists,
`--model <chat-model-id>`, and `base_url: http://localhost:8091/v1` against the mapped
port (LM Studio is the same idea on a different port, serving an OpenAI-compatible route).
Every other block stays as-is.

(f) **The embeddings swap rule** — written out in the next section because it redefines the
collection, never silently.

## Embedding-model changes: the collection + alias rule

One Qdrant collection per embedding model, named `docs_<embedding-model>_v1` (sanitized);
reads go through the `docs_active` alias. Changing the ACTIVE embedding model therefore:

1. Change the `embeddings` block (model, dims, base_url/key, batch_size, `send_dimensions`
   if the model accepts request-side reduction, and the chunker `tokenizer` if wanted).
2. Ingest fully into the NEW collection — re-indexing rides the parse cache (PDFs parse at
   most once, ever) and the dense-vector cache `data/embed_cache.jsonl` (which is keyed by
   model id + text, so a model swap never reuses another model's vectors); the 20-Filing
   corpus is ~10,034 points.
3. Publish the alias ONLY after the full ingest of the new collection succeeded:
   `uv run python -m apps.worker alias --collection <new-collection>` (atomic — reads follow
   immediately; no re-ingest; verify with `alias` print mode + `results/ingest/run_counts.jsonl`).
   A full-list ingest also publishes the alias once its run completes.

The OLD collection keeps its model-tagged vectors — data is never deleted to swap. A
`--limit` run never re-points the alias (a partial corpus definition is not an intent to
shrink); `--prune` with `--limit` is the explicit shrink override.

## Data lifecycle

- `data/` (git-ignored): the two FinanceBench question JSONLs, the Filings' PDFs,
  `data/eval_set.json` (74 Questions, derived by `select`, not hardcoded).
- `data/parse_cache/` — parse-at-most-once across runs. NEVER DELETE: every later
  re-chunking, re-embedding, alias publish, and the idempotency rerun rely on the parse
  cache; hits show `cached: true` in the parse stage logs. (Operator warning, by design.)
- `data/embed_cache.jsonl` — the dense-vector replay cache, keyed by model id + text.
  NEVER DELETE: ingest reruns, crashes, and partial progress replay stored vectors instead
  of re-billing the rate-limited endpoint. A model swap keys a NEW model id, so it never
  reuses the old model's vectors. (Operator warning, by design.)
- `results/` artifacts, per directory:
  - `results/page-offset/` — `digest.md` (the committed offset verdict), `stage_logs.jsonl`.
  - `results/parse-chunk/` — `chunk_report.csv` (per-Filing chunk counts + the six-field
    payload breakdown, `*_ok` columns), `sample_AMD_2022_10K.json` (a full Chunk beside its
    provenance), `cache_hit_proof.jsonl`, `run_stats.json`, `stage_logs.jsonl`.
  - `results/ingest/` — `last_run.json` (per-run counts), `run_counts.jsonl` (append-only
    run ledger — the idempotency series), `point_counts.json`, `stage_logs.jsonl`.
  - `results/ask/` — `last_answer.json` per run, committed console records
    (`run_dense_console.txt`, `run_hybrid_console.txt`), `stage_logs.jsonl`.
  - `results/eval/` — per-(config, mode) files: the append-only ledger CSV
    (`default_dense.csv`, `default_hybrid.csv`), a derived per-question report CSV
    (`*_report.csv`, rebuilt by joining the ledger with the judge file on
    `(financebench_id, mode)`), a judge sidecar CSV when the judged pass ran
    (`*_judge.csv`, one Answer Verdict per row, resumable like the ledger), the
    type-broken summary on *two* surfaces (`*_summary.json` canonical plus the
    human `*_summary.csv`: deterministic means and the three Answer Verdict rates,
    each with its judged count), cumulative manifests (`*_manifest.json` for the
    deterministic pass and `*_judge_manifest.json` for the judged pass: config,
    models, run records, request-count lower bounds), `baseline.json` only after
    an operator `--mark-baseline` run on a completed round (deliberately absent
    otherwise; a partial judged round is refused), the committed id list
    (`sample_11_balanced.txt`), stage logs.

## Measurement praxis

**1. The gold-page-offset probe comes FIRST.** Nothing page-based is trusted before it:
gold pages are 0-indexed, served pages are 1-indexed, and the additive offset is confirmed
by a human, never automatically:

```bash
uv run python -m apps.worker digest --config default
```

Deterministic sample of 10 Questions (cached pool sorted by financebench_id, strided evenly,
at least one gold-page-0 Question guaranteed) printed gold evidence beside parsed pages
N = gold + offset and N+1, with a per-Question verdict and an overall verdict. The
committed probe run: pool of 46 Questions whose Filing had a parse-cache entry, 10-Question
sample, **verdict `served = gold + 1 ✓`** after human confirmation — so `gold_page_offset: 1`
stands and page metrics below are interpreted in served-page space.

**2. Deterministic metrics (always on, per eval row):**

| metric | meaning |
|---|---|
| `filing_hit` | The retrieved, ranked list contains the Filing the Question's evidence lives in. |
| `any_gold_page_hit` | At least one gold page appears among the retrieved pages (per the confirmed offset). |
| `all_gold_pages_hit` | EVERY gold page of the Question appears. |
| `page_mrr` | Mean reciprocal rank of the best gold page among retrieved results. |
| `numeric_match` | Detail column (not judged): numbers from answer vs. gold answer, 1% relative tolerance, units/rounding normalized; n-a when the answer took the insufficiency escape or the gold carries no number. Counted (applicable / n-a) in the summary; it is a deterministic detail, not a judged metric. |

**2b. The judged Answer Verdict (automatic pass, default `both` modes) — over the config's
OWN `eval.judge_llm` endpoint, reading the stored answer and gold answer as text (zero
retrieval calls):**

| metric | meaning |
|---|---|
| `answer_verdict` | One judged class per row: `correct`, `incorrect`, or `refusal`; `n-a` when the row has no verdict (empty text or a judge error). A `refusal` is the answer declining the Question as asked; the ledger's `insufficient` flag is the CAUSE that writes the same verdict with zero judge calls. |
| `accuracy` | `correct / judged`: the share of judged rows whose verdict is `correct`. A `refusal` counts against it. |
| `refusal_rate` | `refusal / judged`: the share of judged rows whose verdict is `refusal`. |
| `incorrect_rate` | `incorrect / judged`: the share of judged rows whose verdict is `incorrect`. |

The three rates share one denominator (the rows with a verdict) and sum to 1 whenever it is
non-zero. The report's verdict cell reads `n-a` until that row's judgment exists, so a
multi-window round stays readable mid-staging; every aggregate prints its judged count and
its `n-a` count beside it (a small denominator cannot masquerade as a rate). The summary
CSV mirrors the console table exactly for the `n`, `filing`, `any_pg`, `all_pg`,
`page_mrr`, `page_mrr_ranked`, `accuracy`, `accuracy_judged`, `refusal_rate`,
`refusal_rate_judged`, `incorrect_rate`, `incorrect_rate_judged` columns.

**3. The (new) dense baseline workflow.** `baseline.json` is NEVER written unless an
operator runs a completed round with `--mark-baseline`; there is no live `baseline.json` in
the results directory until then, and that absence is deliberate. A later run supersedes a
marker only when its operator also passes the flag. The old judged numbers predate the new
suite and live on in `git history` (the commits before the retool) rather than being
re-quoted here as a baseline to beat; the new baseline is the first completed run of the
11-question balanced sample in dense mode under the Answer Verdict, with the hybrid run as
comparison. The marker records the whole artifact family (ledger CSV, judge file, report
CSV, both summary surfaces, manifest) and a metrics snapshot: the deterministic `overall`
block plus the `judge.overall` block verbatim. `--mark-baseline` is written LAST and
refuses a stopped answer pass, a stopped judged pass, or a completed pass that still holds
rows without a verdict; a completed `--judge none` round stays markable and records zero
counts with every rate `null`.

**4. The summary breaks down by question_type.** `*_summary.json` reports one overall block
plus a `by_question_type` block over `domain-relevant` / `metrics-generated` /
`novel-generated` — per-type means decide which retrieval strategy wins per category, not
just on average. A judged round adds a `judge` block with the same two levels, so each
Question type carries its own verdict counts and rates.

**5. Request-budget pacing.** The active stack is the FREE tier: the daily quota is ONE
shared pool (50/day) across all free models the three blocks draw from on run days. Runs
answer + score row by row; when a daily-quota 429 arrives, the run stops cleanly with exit 0
and every completed row is kept: rows are append-only resumable CSV rows keyed
`(financebench_id, mode)` — a rerun re-answers only what is missing instead of re-billing.
The judged pass spends at most one call per row (zero on a flagged refusal), so a complete
verdict pass over the 11-Question sample is at most 6 calls. `--limit N` and
`--ids-file PATH` pace a pass across days deterministically; retry/backoff absorbs burst
429s and transient 5xx within the configured `retries` budget (ADR-0002).

## Answer behaviors

- Sources enter the prompt NUMBERED `[1]..[n]` in retrieval (or rerank) rank order, each
  with `doc_name`, served page, and section path. An answer's `[n]` Citation maps
  mechanically back to rank n of that same list — no model cooperation needed; markers
  pointing past the numbered sources are dropped, never guessed into a chunk.
- Insufficiency is a CONTRACT: when the sources do not support an answer, the reply is
  exactly "The sources do not contain sufficient information to answer this question." —
  the same phrase a detector matches, so the escape is mechanical and distinguishable from
  retrieval failure styles.
- Numeric Questions: state the units and give a brief calculation showing how the number
  derives from the sources — that is what `numeric_match` audits.
- `temperature` is PINNED to 0 at the adapter (config values cannot override), so
  completions are deterministic per retrieval window and re-sends are side-effect-free.
- Transports retry on burst 429s + transient 5xx with exponential backoff (ADR-0002); a
  daily-quota 429 raises immediately (only a reset can succeed).
- Artifacts: `results/ask/last_answer.json` (question, config name, mode/top-k, the answer
  with its citations, the numbered sources with full provenance, per-stage latencies) and
  appended stage logs. Committed console records exist for both retrieval modes.

## Reranker — implemented, default OFF

`rag_core.reranker` is a TEI-shaped `POST /rerank` client behind the `Reranker` interface.
It is OFF by default (`reranker.enabled: false`) and OFF in the baseline by principle: the
flag gate means reranking never quietly enters a measured result; a CLI `--rerank` can
force ONE call at a time (`uv run python -m apps.cli ask "<question>" --rerank`). Enabling
it deliberately means: uncomment the commented compose service (TEI with
`BAAI/bge-reranker-v2-m3`, mapped port 8082), point `reranker.base_url` at it in a config
overlay, then set `reranker.enabled: true` — reranked calls appear side by side with the
baseline (never replacing it, per the measurement praxis).

## The judged Answer Verdict — automatic pass, multi-window honest

The judged pass is BUILT IN to `apps.eval run` (default `--judge both`) and runs after the
answer passes, over the config's OWN `eval.judge_llm` block (the judge never couples to
`serving.llm`). It writes one `answer_verdict` per row — `correct`, `incorrect`, or
`refusal` — and the summary turns those verdicts into `accuracy`, `refusal_rate`, and
`incorrect_rate`; see the table in Measurement praxis. Relevant to pacing:

- The pass is CSV-in / verdicts-out: it reads the ledger's stored answer (Citation markers
  stripped) and its gold answer, and never touches retrieval, embeddings, or Qdrant. Each
  row costs at most one judge call; a flagged refusal writes `refusal` with zero calls.
- The free-pool daily quota is one shared pool across all three model blocks on run days,
  so a full round stages across daily windows.
- Rows append to a per-(config, mode) judge sidecar (`*_judge.csv`, exactly
  `financebench_id, mode, config, question, type, answer_verdict`) keyed by
  `(financebench_id, mode)`; already-judged rows are skipped on every rerun, so each
  window is resumable. A daily-quota 429 stops the pass cleanly with exit 0 and leaves
  the resume state (`remaining_fids`) in `*_judge_manifest.json`; other transport failures
  exit non-zero and surface real provider breakage.
- Honesty about missing verdicts: a row with empty stored/gold text or a judge error is recorded `n-a`
  and counted, never scored as zero. A completed pass re-renders the summary's `judge`
  block and both summary surfaces from the same dict; `--judge none` keeps the whole
  round deterministic-only (zero judge calls, no `judge` block, every report verdict
  `n-a`) for a cheap round or a bad quota day.
- `--judge none|dense|hybrid|both` narrows where judged spend lands: `--mode hybrid
  --judge both` judges hybrid only; `--mode both --judge dense` judges dense only.

## Acceptance walkthrough

No separate runbook file exists for milestone 1. This SECTION plus the ticket-09 record in
`.scratch/rag-m1/spec.md Further Notes` ARE the acceptance pointer surface: each criterion
of the spec's acceptance sentence maps to the proving command(s), its COMMITTED artifact,
and the README section that documents it.

| acceptance criterion (spec) | command / action | proof artifacts (committed) | README section |
|---|---|---|---|
| compose starts Qdrant (+TEI as fallback) and ingest twice is duplicate-proven | `docker compose up -d`; `uv run python -m apps.worker ingest --config default` twice | `results/ingest/run_counts.jsonl` (final run 10,034 pts then `points_added: 0`), `results/ingest/last_run.json`, `docker-compose.yml` | Quickstart · Command reference: apps.worker · Data lifecycle |
| ask with `--show-chunks` yields a cited answer plus ranked chunks | `uv run python -m apps.cli ask "<question>" --show-chunks` | `results/ask/last_answer.json`, `results/ask/run_dense_console.txt`, `results/ask/run_hybrid_console.txt`, `results/ask/stage_logs.jsonl` | Command reference: apps.cli · Answer behaviors |
| dense and hybrid eval runs produce the spec CSV and type-broken summary; dense saved as baseline | `uv run python -m apps.eval run --config default --mode both` (`--mark-baseline` on the dense classification) | `results/eval/default_dense.csv` + `default_dense_summary.json` + `default_hybrid.csv` + `default_hybrid_summary.json`, `results/eval/default_dense_manifest.json`, `results/eval/baseline.json` | Measurement praxis · Command reference: apps.eval |
| endpoint swaps work by config/env alone | edit `configs/<name>.yaml` blocks only (the active overlay IS the proof: ADR-0003 supersedes ADR-0001's embeddings anchor with zero pipeline change) | `docs/adr/0001-provider-agnostic-model-endpoints.md`, `docs/adr/0003-milestone-1-embeddings-moved-to-the-hosted-free-route.md`, `configs/default.yaml` | Provider swap recipes · Config reference |
| README documents the three commands and the config options | this document | `README.md` (Command reference + Config reference sections) | whole document |

## Development

```bash
uv sync                 # environment (Python >= 3.13)
uv run pytest           # unit + seam suite: 400 tests, network-free, Qdrant-free
uv run ruff check       # lint (E, F, I; line length 100)
```

Reading order for context: `GLOSSARY.md` (the project's one vocabulary — Filing, doc_name,
Chunk, served page, gold page, gold page offset, eval set, doc-selection list, baseline,
Citation, endpoint, retrieval mode), `docs/adr/0001-provider-agnostic-model-endpoints.md`
(the swap contract), `docs/adr/0002-transient-transport-failures-are-retried.md` (retry
policy), `docs/adr/0003-milestone-1-embeddings-moved-to-the-hosted-free-route.md`
(embeddings routing supersedence),
`docs/adr/0006-answer-verdict-replaces-the-claim-level-judged-suite.md`
(the Answer Verdict replaces the claim-level suite; ADR-0004's judged-metric part is
superseded, one judge call per answered Question, staged across daily quota windows).
Tracker convention: milestone/issue markdown files live
under `.scratch/rag-m1/issues/` (see `docs/agents/issue-tracker.md`).

---

`rag-product` v0.1.0 — Retrieval-augmented QA over SEC filings, evaluated on FinanceBench
(milestone 1). Author: Me-HDi.
