# Milestone 1's embeddings ride the hosted free route, not local TEI (supersedes the local-TEI anchor of 0001)

Ticket 04 (`c5769b7`) moved the ACTIVE embeddings position to OpenRouter's OpenAI-compatible
route with `nvidia/nemotron-3-embed-1b:free` (2048-d, `send_dimensions: false`, 256-text batch
cap) and chat to `nvidia/nemotron-3.5-super-vl:free` — one free-pool OpenRouter key serves all
three model blocks (serving.llm, embeddings, eval.judge_llm). ADR-0001's architecture stands
unchanged (provider-agnostic endpoints, one Qdrant collection per embedding model behind the
`docs_active` alias, config-only swaps) — what is superseded is its opening wager that
embeddings anchor LOCALLY because they are the expensive-to-change dependency: with the
collection-per-model rule, an embedding-model swap re-indexes only into a new collection and
switches the alias atomically, so hosting embeddings costs no architecture, only the daily
free-quota share the ingest spends once.

## Status

accepted — supersedes the "milestone 1 starts local-TEI embeddings" anchor of ADR-0001

## Consequences

- `configs/default.yaml` (the active overlay) embeds hosted; the local TEI position survives as
  the FALLBACK (`src/rag_core/base.yaml` defaults point at `localhost:8081/v1` and compose keeps
  the TEI service up) — proving the 0001 swap story by existing, not by being the default.
- The daily free-hosted quota is shared across all three model blocks; long passes stage across
  daily windows (eval runs and ragas judging pause on the clean daily-429 stop and resume from
  their append-only artifacts).
- Re-indexing on an embedding-model change is real but bounded: the 20-Filing corpus is 10,034
  points; ingest replay rides the parse cache and the dense-vector cache (`data/embed_cache.jsonl`,
  keyed by model id + text).
- The doc-name drift that motivated this record: ADR-0001's "active TEI" wording and the compose
  header described the intended position, the config surface made the hosted route live — the
  README documents the config as authoritative.
