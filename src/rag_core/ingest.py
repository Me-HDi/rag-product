"""Store: Qdrant collection naming, bootstrap, idempotent ingest, alias control.

One Qdrant collection per embedding model, named by a sanitized
`docs_<embedding-model>_v1` pattern (spec Implementation Decisions): the active
model names the collection, the `docs_active` alias stands over it, and a
successful full ingest publishes the alias and prunes points of Filings no
longer in the doc-selection list.

Pipeline shape, kept config- and client-agnostic so tests can run it over a
fake client seam (section Testing Decisions; the acceptance runbook proves the
store-facing behaviors against the live stack):

    fetch → parse (cache) → chunk → embed (dense + sparse) → upsert → alias, prune

Point identity comes from `chunking.point_id(doc_id, chunk_hash)` — deterministic
uuid5 — so a re-ingest overwrites the same point ids instead of duplicating
them: run-twice is duplicate-proven by construction, verified by point counts.

NOTE on stale deletion: a LIMITED ingest (`--limit N`, the first N Filings of
the doc-selection list) NEVER deletes anything. A partial run does not redefine
the corpus — it builds a first-N slice of it, and pruning there (a) would
delete Filings whose ingest is simply deferred and (b) would make grow/shrink
impossible within one list. Deletion fires only when the run covers the FULL
doc-selection list (or the operator forces it with `--prune` after a `--limit`
slice, an explicit intent to shrink).
"""

from __future__ import annotations

import re

# The stable alias the application reads through (spec Implementation Decisions).
DOCS_ACTIVE_ALIAS = "docs_active"

# Named vectors of the milestone collections: dense cosine + BM25-sparse with IDF.
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_S_SUFFIX = "_v1"  # the collection-suffix version pin


def collection_for_model(embedding_model: str) -> str:
    """The collection name for one embedding model: `docs_<model>_v1`, sanitized.

    Lowercased, every run of non-alphanumeric characters becomes one `_`
    (`BAAI/bge-m3` → `docs_baai_bge_m3_v1`), so HF model names of any shape map
    to legal Qdrant collection names without a lookup table.
    """
    sanitized = re.sub(r"[^a-z0-9]+", "_", embedding_model.strip().lower())
    return f"docs_{sanitized.strip('_')}{_S_SUFFIX}"
