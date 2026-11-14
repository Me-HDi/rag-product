# Chunk payload text carries a contextual header: doc_name + headings path prepended at the single enrichment point

The milestone-1 spec parked contextual headers Out of Scope with the enrichment point
(`assemble_chunk_text`) built and the headers "not built yet". This record lands them:
the payload text of every chunk is now the header — the filing's doc_name and its
headings path joined with `" > "` onto one line, a blank line, then the
Docling-serialized chunk text — so embeddings and the numbered prompt sources both see
WHERE a chunk sits (filing identity and section provenance) without any retrieval-side
assembly. An empty header (no doc_name and no headings) leaves the chunker's text
verbatim.

## Status

accepted — supersedes the spec's "contextual headers are not built yet" Out-of-Scope line

## Consequences

- **Chunk identity changes and a collection rebuild is required.** `chunk_hash` is
  computed over the assembled payload text, so every chunk's hash (and point id) changes.
  A re-ingest writes NEW points next to the old-hash points — the idempotency rerun and
  the full-list prune both assume the SAME chunk content and will not remove the stale
  ones. The only clean path is dropping each model-tagged collection and re-running a
  FULL ingest (parse cache and the dense-vector cache both replay: no re-parsing, and the
  dense embeds re-bill once because the header changed the texts); the alias re-publishes
  onto the rebuilt collection.
- The header is prepended AFTER the chunker's token budget, so payload text runs a few
  tokens over the chunker's budget — tens of tokens against `embeddings.chunk_max_tokens`
  (currently 1024, far under the active model's 4096-token input limit).
- Grep-ability is preserved by construction: `assemble_chunk_text` remains the package's
  only chunk-text writer (structurally guarded by a test), and the header is derived from
  identity inputs the payload already carries (doc_name, section_path) — no new payload
  fields.
- Eval contexts replay from stored points, so faithfulness-style metrics must be judged
  against a uniformly rebuilt collection — a mixed old/new collection would surface as
  replay drift, not as a code path change.
