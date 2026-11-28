# rag-product

**A retrieval-augmented QA system over SEC filings, built as a thin end-to-end slice and measured on FinanceBench.**

`rag-product` parses real 10-K/10-Q/8-K filings, indexes them for dense and hybrid retrieval, answers questions with citations, and scores every answer two ways: deterministic retrieval metrics and an LLM-judged answer verdict. Model endpoints are swappable by config; the pipeline code carries no provider names.

The point of the repo is not "a RAG demo". It is the engineering around one: reproducible ingestion, content-addressed chunks, idempotent upserts, resumable evaluation under a real rate limit, and metrics that report what they actually measured.

---

## What is built

| Capability | Status | Notes |
|---|---|---|
| PDF ingestion | ✅ | Docling parse, TableFormer `accurate` mode, born-digital (no OCR) |
| Chunking | ✅ | Docling `HybridChunker`, tokenized against the active embedding model, 512-token budget |
| Contextual chunk headers | ✅ | `doc_name > section path`, then the chunk text (ADR-0005) |
| Embedding + indexing | ✅ | OpenAI-compatible embeddings, deterministic point IDs, stale prune, atomic alias publish |
| Dense retrieval | ✅ | Qdrant named-vector query through the `docs_active` alias |
| Hybrid retrieval | ✅ | Dense + client-side BM25 sparse prefetch, fused with RRF (k=60) |
| Reranking | ✅ implemented, default off | TEI `/rerank` client behind a seam; never enters a baseline silently |
| Answering | ✅ | Numbered sources, mechanical `[n]` citations, pinned `temperature=0` |
| Insufficiency contract | ✅ | Exact phrase detected mechanically, zero generation calls on zero retrieval |
| Deterministic eval | ✅ | Filing hit, page hit (@k), page MRR, numeric match |
| LLM-judged eval | ✅ | One `correct` / `incorrect` / `refusal` verdict per row |
| Resumable runs | ✅ | Append-only ledgers, per-row resume keys, clean stop on daily quota |
| Baseline marker | ✅ | Only written when an operator passes `--mark-baseline` on a completed round |
| Provider-agnostic config | ✅ | Base config + overlay + secrets; swap endpoints without code changes |
| Offline test suite | ✅ | 400 tests, no network, no Qdrant required |

---

## Architecture

### Offline: corpus build

```mermaid
flowchart LR
    A[FinanceBench questions] --> B[select]
    B --> C[Doc-selection list<br/>20 filings]
    C --> D[PDF fetch]
    D --> E[Docling parse<br/>parse cache]
    E --> F[HybridChunker<br/>+ contextual header]
    F --> G[Dense embeddings<br/>+ BM25 sparse]
    G --> H[(Qdrant<br/>docs_active alias)]
    G -.-> I[(Embed cache<br/>model + text keyed)]
```

Every stage is resumable by construction: parsed PDFs are cached once and reused, dense vectors are replayed from a persistent cache, and Qdrant point IDs are deterministic (`uuid5(doc_id, chunk_hash)`), so rerunning ingest adds zero duplicates.

### Online: ask

```mermaid
flowchart LR
    Q[Question] --> R[Retriever]
    H[(Qdrant<br/>docs_active)] --> R
    R -->|dense or hybrid RRF| X{Reranker<br/>off by default}
    X --> P[Prompt with numbered sources]
    P --> L[Chat LLM<br/>temperature 0]
    L --> A[Cited answer]
    L --> N[Exact insufficiency statement]
```

The core call is a plain function — `rag_core.pipeline.answer(question, config)` — with retriever, reranker, and LLM injectable. The CLI, eval runner, and future API all consume the same callable.

### Evaluation

```mermaid
flowchart LR
    E1[Eval runner] --> E2[Answer pass<br/>retrieve → generate → score]
    E2 --> E3[Ledger CSV<br/>one row per question × mode]
    E3 --> E4[Report CSV<br/>+ Answer Verdict]
    E3 --> E5[Judge pass<br/>stored answer vs gold]
    E5 --> E6[(Judge sidecar CSV<br/>resumable)]
    E4 --> E7[Summary JSON + CSV<br/>overall and by question type]
    E6 --> E7
    E7 --> E8{"--mark-baseline?"}
    E8 -->|yes| E9[(baseline.json)]
```

The answer pass is deterministic and append-only. The judged pass is decoupled: it reads the stored answer and the gold answer as text, never re-runs retrieval, and costs at most one judge call per answered row. Every aggregate reports its denominator, so a three-row subgroup cannot masquerade as a reliable rate.

---

## Components

| Module | Responsibility |
|---|---|
| `rag_core/config.py` | Base + overlay deep merge, secrets last, `api_key` / `api_key_env` resolution |
| `rag_core/data.py` | FinanceBench question-data fetcher (missing files only) |
| `rag_core/selection.py` | Greedy doc-selection; writes `configs/docs_20.txt` and the eval set |
| `rag_core/parsing.py` | PDF fetch, Docling parse, parse cache |
| `rag_core/chunking.py` | `HybridChunker`, contextual headers, content hashes, deterministic IDs |
| `rag_core/embeddings.py` | OpenAI-compatible dense adapter, sparse BM25, endpoint probe, vector cache |
| `rag_core/ingest.py` | Collection per embedding model, upsert, prune, alias publish |
| `rag_core/retrieval.py` | Qdrant `Retriever`: dense and hybrid RRF |
| `rag_core/reranker.py` | TEI `/rerank` client, gated off by default |
| `rag_core/llm.py` | Chat adapter, pinned temperature, retry/backoff |
| `rag_core/prompts.py` | Numbered-sources prompt, citation parsing, insufficiency phrase |
| `rag_core/pipeline.py` | `answer(question, config)`: retrieve → rerank? → prompt → generate |
| `rag_core/eval.py` | Eval runner, metrics, ledger, summary, baseline marker |
| `rag_core/judging.py` | Judged answer-verdict pass and its resumable sidecar |
| `rag_core/reporting.py` | Per-question report (ledger × judge join) |
| `rag_core/page_offset.py` | Gold-page-offset probe |
| `rag_core/interfaces.py` | `LLM`, `Embeddings`, `Retriever`, `Reranker` Protocols |
| `apps/worker` | `select`, `parse`, `ingest`, `alias`, `digest` |
| `apps/cli` | `ask` |
| `apps/eval` | `run` |

A few design choices worth calling out:

- **One collection per embedding model.** Collections are named `docs_<model>_v1`; reads go through the `docs_active` alias. Changing embedding models never mutates existing vectors — you ingest a new collection, then atomically re-point the alias.
- **Deterministic IDs and caches.** A crashed ingest resumes without re-billing. A full-list rerun adds `points_added: 0`.
- **The reranker is a gate, not a default.** `reranker.enabled: false`; a CLI flag can force one call. Reranking cannot silently enter a measured result.
- **The insufficiency escape is mechanical.** The exact phrase is shared by the prompt and the detector, so refusals are distinguishable from retrieval failure without model cooperation.
- **Page numbers are corrected before they are trusted.** FinanceBench gold pages are 0-indexed; Docling served pages are 1-indexed. A deterministic probe (`worker digest`) prints gold evidence beside parsed pages; the committed verdict is `served = gold + 1`, confirmed by a human, and page metrics stay gated behind it.

---

## Evaluation results

**Snapshot:** 20 filings → 10,150 chunks → 10,034 unique Qdrant points (116 duplicate chunk hashes collapse under deterministic IDs). Evaluation on the committed 11-question balanced sample, dense mode, top-k 8, gold-page offset 1.

### Retrieval and answer quality

| Metric | Result | Denominator |
|---|---|---|
| Filing hit | **100.0%** | 11 / 11 |
| Any gold page hit | **90.9%** | 10 / 11 |
| All gold pages hit | **90.9%** | 10 / 11 |
| Page MRR | **0.556** | 10 rows with a page hit |
| Numeric match (1% tolerance) | **40.0%** | 2 / 5 applicable; 6 `n-a` |

### Answer Verdict (LLM-judged)

| Verdict | Count | Rate |
|---|---|---|
| `correct` | 5 | **Accuracy 45.5%** |
| `refusal` | 5 | **Refusal rate 45.5%** |
| `incorrect` | 1 | **Incorrect rate 9.1%** |
| `n-a` | 0 | — |
| **Judged** | **11** | 100% of rows |

The three rates share one denominator and sum to 100% over judged rows.

### Breakdown by question type

| Type | n | Filing | Any page | All pages | Page MRR | Accuracy | Refusal | Incorrect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `domain-relevant` | 4 | 100% | 75.0% | 75.0% | 0.708 | 25.0% | 50.0% | 25.0% |
| `metrics-generated` | 3 | 100% | 100% | 100% | 0.567 | 33.3% | 66.7% | 0.0% |
| `novel-generated` | 4 | 100% | 100% | 100% | 0.433 | 75.0% | 25.0% | 0.0% |

### How to read these numbers

- **Filing hit is near-ceiling by construction.** The corpus is the 20 filings selected to cover the questions; the informative retrieval signal is at page level.
- **Page hit is the retrieval number to watch.** 10 of 11 questions had a gold page in the top 8; `page_mrr` accounts for rank, not just presence.
- **Refusals are the main quality gap.** The strict insufficiency contract turns weak retrieval into an explicit refusal rather than a plausible-sounding wrong answer. Refusals count against accuracy.
- **Numeric match is a deterministic detail, not a judged metric.** It returns `n-a` when either side carries no comparable number; 6 of 11 rows were `n-a`.
- **This is an 11-question sample, not a leaderboard.** Treat it as directional evidence and a working evaluation harness, not a FinanceBench ranking.

**Honest caveats.** Only the dense run is stored in this snapshot; hybrid retrieval is implemented and runnable but not yet measured in a committed eval round. The judged pass completed across two resumable passes and two judge endpoints after an upstream 503 — the resumability is the point. No `baseline.json` exists yet; marking a baseline is a deliberate operator action on a completed round.

**Committed artifacts:** `results/eval/default_dense.csv` (ledger), `default_dense_report.csv` (per-question join), `default_dense_judge.csv` (verdicts), `default_dense_summary.json` / `.csv` (aggregates), and both manifests. The ingestion ledger is `results/ingest/run_counts.jsonl`; the page-offset verdict is `results/page-offset/digest.md`.

### Metrics defined

| Metric | Definition |
|---|---|
| **Filing hit** | The gold filing appears anywhere in the retrieved top-k |
| **Any gold page hit** | At least one mapped gold page appears in the retrieved top-k |
| **All gold pages hit** | Every mapped gold page of the question appears |
| **Page MRR** | Mean of `1 / rank` of the first retrieved chunk on a gold page |
| **Numeric match** | Answer and gold numbers agree within 1% relative tolerance after unit/scale/percent normalization |
| **Answer Verdict** | One judged class per row: `correct`, `incorrect`, or `refusal` |
| **Accuracy** | `correct / judged`; refusals count against it |
| **Refusal rate** | `refusal / judged` |
| **Incorrect rate** | `incorrect / judged` |

---

## Quickstart

Requirements: **Python ≥ 3.13** (managed by `uv`) and **Docker**.

```powershell
uv sync

# Local secrets. configs/secrets.yaml is git-ignored — never commit it.
Copy-Item configs/secrets.example.yaml configs/secrets.yaml
# Fill in embeddings.api_key, serving.llm.api_key, eval.judge_llm.api_key

docker compose up -d        # Qdrant is required; TEI is the local embeddings fallback
```

Then build the corpus and ask a question:

```powershell
uv run python -m apps.worker select
uv run python -m apps.worker ingest --config default
uv run python -m apps.worker digest --config default
uv run python -m apps.cli ask "What industry does AMCOR primarily operate in?" --show-chunks
```

The active overlay embeds through a hosted OpenAI-compatible endpoint, so TEI is not consulted by default. Qdrant must still be running: vectors live there, including the client-side BM25 sparse index. TEI's first boot downloads the fallback model (~2.3 GB); you can stop that container after compose starts if you only use the hosted route.

Ordering matters:

1. `select` fetches the FinanceBench question data and derives the 20-filing list covering 74 of the 150 open questions.
2. `parse`/`ingest` reuse cached parses and cached dense vectors; the first run is the expensive one.
3. `digest` is the human gate for the gold-page offset. Do not trust page metrics before it.
4. `eval` bills one chat call per unanswered row and at most one judge call per answered row.

---

## Commands

All commands run from the repo root as `uv run python -m apps.<name> ...`.

### Corpus management — `apps.worker`

| Command | What it does |
|---|---|
| `select` | Fetch question JSONLs (missing only), derive the greedy doc-selection list, write `configs/docs_20.txt` + `data/eval_set.json` |
| `parse [--limit N]` | Fetch and parse PDFs, chunk against the active embedding tokenizer, write `results/parse-chunk/` |
| `ingest [--limit N] [--prune]` | Embed and upsert chunks; a full run prunes stale filings and publishes `docs_active` |
| `alias [--collection NAME]` | Print the current alias target, or atomically re-point it to another collection |
| `digest [--sample-size N] [--results-dir PATH]` | Gold-page-offset probe; writes a human-reviewable verdict |

```powershell
uv run python -m apps.worker select
uv run python -m apps.worker parse --config default --limit 3
uv run python -m apps.worker ingest --config default
uv run python -m apps.worker ingest --config default          # rerun: points_added -> 0
uv run python -m apps.worker alias --config default
uv run python -m apps.worker alias --config default --collection docs_<model>_v1
uv run python -m apps.worker digest --config default --sample-size 10
```

Ingest exits `0` normally and `1` only when filings fail. A `--limit` run is a partial slice: it never prunes and never re-points the alias. `--prune` with `--limit` is the explicit "shrink" override.

### Asking — `apps.cli`

| Flag | Default | Effect |
|---|---|---|
| `question` | required | Question text, quoted |
| `--config` | `default` | Named config overlay |
| `--mode dense\|hybrid` | `dense` | Dense vector search, or dense + BM25 fused with RRF |
| `--top-k N` | config (`8`) | Override retrieval depth for this call |
| `--rerank` | off | Force the rerank stage for this call |
| `--show-chunks` | off | Print `rank \| score \| doc_name \| served page \| snippet` |

```powershell
uv run python -m apps.cli ask "What industry does AMCOR primarily operate in?" --show-chunks
uv run python -m apps.cli ask "Is CVS Health a capital-intensive business based on FY2022 data?" --mode hybrid
uv run python -m apps.cli ask "What was the largest liability in American Express's Balance Sheet in 2022?" --top-k 12 --rerank
```

Each run writes `results/ask/last_answer.json` (answer, citations, numbered sources with provenance, stage timings) and appends stage logs.

### Evaluation — `apps.eval`

| Flag | Default | Effect |
|---|---|---|
| `--config` | `default` | Config recorded in every artifact |
| `--mode dense\|hybrid\|both` | `dense` | Retrieval mode for the answer pass |
| `--limit N` | none | Cap the question count in stable id order |
| `--ids-file PATH` | none | Committed id list; its order is the run order |
| `--judge none\|dense\|hybrid\|both` | `both` | Which modes get the judged pass; `none` keeps the round deterministic-only |
| `--mark-baseline` | off | Mark this completed round as the official baseline-to-beat |
| `--results-dir` | `results/eval` | Artifact directory |

```powershell
# Full configured eval
uv run python -m apps.eval run --config default --mode dense --judge both

# Current committed sample, both retrieval modes, judged
uv run python -m apps.eval run --config default --mode both --ids-file results/eval/sample_11_balanced.txt

# Cheap deterministic round, no judge spend
uv run python -m apps.eval run --config default --mode dense --judge none

# Compare per question type
Get-Content results/eval/default_dense_summary.csv
```

Exit codes: `0` on a completed run and on a clean daily-quota stop (rows and resume state kept); `1` on a transport failure the retry/backoff budget could not absorb. Rerunning resumes only missing `(financebench_id, mode)` rows.

### Development

```powershell
uv run pytest          # 400 tests, network-free, Qdrant-free
uv run ruff check      # E, F, I; line length 100
pre-commit install     # ruff lint gate on every commit
```

---

## Configuration

Config resolves in three layers:

1. `src/rag_core/base.yaml` — packaged defaults.
2. `configs/<name>.yaml` — named overlay, deep-merged (nested dicts merge, scalars/lists replace).
3. `configs/secrets.yaml` — merged last, git-ignored, raw `api_key` values only.

Active configuration (`configs/default.yaml`):

| Block | Active value |
|---|---|
| Chat LLM | `https://openrouter.ai/api/v1` · `nvidia/nemotron-3.5-super-vl:free` · temp `0` |
| Embeddings | `https://openrouter.ai/api/v1` · `nvidia/nemotron-3-embed-1b:free` · 2048 dims · batch 256 |
| Sparse | `Qdrant/bm25` via FastEmbed, IDF modifier |
| Store | `http://localhost:6333`, alias `docs_active` |
| Retrieval | top-k `8`, prefetch ×`4`, RRF `k=60` |
| Chunking | `chunk_max_tokens: 512`, tokenizer matches the embedding model |
| Parsing | Docling, OCR off, TableFormer `accurate`, 12 threads |
| Reranker | off (`enabled: false`), TEI-shaped `/rerank` |
| Judge | `nvidia/nemotron-3-ultra-550b-a55b:free` · temp `0` · max tokens `8192` |
| Page mapping | `gold_page_offset: 1` (human-confirmed) |
| Numeric tolerance | `0.01` (1% relative) |

**Swapping a provider is a config edit.** Every model dependency sits behind an interface; provider, `base_url`, model, dimensions, and key come from config or env. Changing chat or judge providers does not touch the index. Changing embeddings creates a new collection:

```powershell
# 1. Edit the embeddings block (model, dimensions, base_url, key, tokenizer)
# 2. Ingest fully into the new collection
uv run python -m apps.worker ingest --config <name>
# 3. Re-point reads atomically
uv run python -m apps.worker alias --config <name> --collection docs_<new-model>_v1
```

Old vectors are never deleted to swap models. The alias decides which collection reads hit.

### Data lifecycle

| Path | Contents | Tracked? |
|---|---|---|
| `data/` | FinanceBench JSONLs, PDFs, eval set, caches | No |
| `data/parse_cache/` | Parse-at-most-once artifacts | No |
| `data/embed_cache.jsonl` | Dense-vector replay cache keyed by model + text | No |
| `configs/docs_20.txt` | Committed doc-selection list | Yes |
| `results/` | Run artifacts, ledgers, summaries | Partially (provenance artifacts force-added) |

`data/parse_cache/` and `data/embed_cache.jsonl` should not be deleted: every re-chunk, re-embed, and idempotency rerun replays from them. A model swap keys a new cache namespace, so vectors are never reused across models.

---

## Project layout

```
apps/
  worker/__main__.py     select | parse | ingest | alias | digest
  cli/__main__.py        ask
  eval/__main__.py       run
src/rag_core/            pipeline logic and the only provider seams
  base.yaml              packaged base config
configs/
  default.yaml           active overlay
  docs_20.txt            committed doc-selection list
  secrets.example.yaml   secret shape (real file is git-ignored)
docs/adr/                0001 provider-agnostic endpoints
                         0002 retry policy
                         0003 embeddings routing supersedence
                         0004 answer-level judged metrics (superseded in part)
                         0005 contextual chunk headers
                         0006 Answer Verdict replaces the claim-level suite
results/                 ledgers, reports, summaries, probes, console records
tests/                   400 offline tests
GLOSSARY.md              the project's canonical vocabulary
CODING_STANDARDS.md      review-time judgement rules
```

---

## Design decisions

The ADRs in [`docs/adr/`](docs/adr) record the decisions that shape the code:

- **ADR-0001 — provider-agnostic endpoints.** Pipeline code depends on Protocols; endpoints are config.
- **ADR-0002 — transient transport failures are retried.** Exponential backoff for burst 429s and 5xx; daily-quota 429s stop cleanly.
- **ADR-0003 — embeddings moved to a hosted route.** Same interface, different config; local TEI remains the fallback.
- **ADR-0004 — answer-level judged metrics** replaced judged retrieval metrics (partly superseded).
- **ADR-0005 — contextual chunk headers.** Retrieval and answering see the filing and section path with the text.
- **ADR-0006 — one Answer Verdict per question.** Three interpretable rates replace a claim-level score; one judge call per answered row.

`GLOSSARY.md` is the single source of truth for terms such as **Filing**, **Chunk**, **served page**, **gold page**, **insufficiency**, and **refusal**.

---

## Limitations and next steps

- **Sample size.** The committed round is 11 questions. The harness supports the full 74-question eval set; running it is a quota and pacing exercise, not a code change.
- **Dense-only measurement.** Hybrid retrieval is implemented and available in `ask` and `eval`; it needs a committed eval round to compare.
- **Refusal rate.** 5 of 11 answers declined the question. The next iteration should separate genuine corpus gaps from retrieval rank failures (the per-type page MRR is the place to start).
- **No production surface yet.** CLI-first by design; `pipeline.answer()` is the seam an API would wrap.
- **Single benchmark.** FinanceBench open set, English SEC filings only.
- **No baseline marked.** `results/eval/baseline.json` is intentionally absent until a completed round is marked with `--mark-baseline`.


