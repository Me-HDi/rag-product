# 01: Core skeleton — interfaces, config layering, logging, tooling

**What to build:** A developer opening the repo finds the milestone's foundation instead of a stub: the `rag_core` package alive with the four model interfaces (`LLM`, `Embeddings`, `Retriever`, `Reranker`, provider-agnostic Protocols per ADR-0001 — no provider names anywhere in package code), a config loader that layers a named YAML config over a base config (deep-merge, with the resolved config name carried on the result), a structured JSON-lines per-stage logging helper (stage, latency, payload fields), the three thin `apps` CLIs present as scaffolding (`--help` runs for worker, cli, eval), and the dev toolchain green: `ruff` clean, `pytest` running, and the lockfile carrying the verified pins (qdrant-client 1.19.1, fastembed 0.9.0, langchain-openai, ragas 0.4.3 with its `datasets>=4` constraint).

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] pytest green with tests for config layering (base + named overlay deep merge; config name recorded on result) and the JSONL stage-logger contract (per-stage record carries stage name, latency, and payload fields)
- [x] the four interfaces exist as Protocols consumed by nothing yet but ready as the system's seams
- [x] lockfile pins the verified dependency versions; ruff passes; retired stub package and its console-script entry removed from pyproject
- [x] apps worker/cli/eval scaffolding exists, each responding to `--help`
- [x] Spec: spec.md (this directory) — sections Implementation Decisions, Testing Decisions

## Resolution

Branch `feat/01-core-skeleton`, merged to `milestone-1` as d638531. `rag_core` package (interfaces.py Protocols `LLM`/`Embeddings`/`Retriever`/`Reranker` + Chunk, config.py deep-merge loader over packaged base.yaml, logging_setup.py JSONL stage logger), apps worker/cli/eval `--help` scaffolding, stub `rag_product` retired. Lockfile pins verified: qdrant-client 1.19.1, fastembed 0.9.0, ragas 0.4.3 (datasets 5.1.0), langchain-openai 1.7.2, docling 2.140.0. Gates: pytest 20 passed, ruff clean. Orchestrator follow-up commit 14321ba added the git-ignored `configs/secrets.yaml` overlay (layers last) + `resolve_api_key` (api_key beats api_key_env) for the local-key story.
