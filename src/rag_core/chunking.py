"""Chunk building for Filings and the point identity that makes ingestion idempotent.

Identity composition (all uuid5/v1-fixed-once, stable across processes and runs):

- `doc_id`: uuid5 of the doc_name under the namespace frozen below. A uuid4 was drawn
  once out of band into `DOC_ID_NAMESPACE` and is never regenerated; it exists only so
  uuid5(name) has a namespace — it is not a secret and carries no semantics.
- `chunk_hash`: content identity (sha256 hex) over doc_name + section_path + chunk text;
  the same chunk forever means the same hash, wherever and whenever it was (re)built.
- `point_id`: uuid5 under the doc_id itself (namespace = doc_id's UUID value) over the
  chunk_hash, so a store key for (filing, chunk) is derivable without any store.

Chunk text must be assembled exclusively by `assemble_chunk_text` — it is the single
enrichment point (future contextual headers plug in there; none are prepended yet).
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence

# Frozen-once namespace for uuid5 identities derived from doc_names (documented above).
DOC_ID_NAMESPACE = uuid.UUID("7567881f-c688-4298-ac68-6e2729bd4217")

_SEPARATOR = "\x1f"  # unit separator: joins identity fields into one hashable seed


def doc_id(doc_name: str) -> str:
    """The deterministic document id of a Filing: uuid5 of its doc_name."""
    return str(uuid.uuid5(DOC_ID_NAMESPACE, doc_name))


def chunk_hash(doc_name: str, section_path: Sequence[str], text: str) -> str:
    """The content identity of a chunk: sha256 over doc_name, section path, and text.

    Identity fields join with a unit separator so field boundaries can never be
    forged by the chunk text itself.
    """
    seed = _SEPARATOR.join((doc_name, *section_path, text))
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def point_id(doc_id: str, chunk_hash: str) -> str:
    """The store point id for a chunk: uuid5 over doc_id (as namespace) and chunk_hash.

    Deterministic, so re-ingesting a re-chunked Filing produces the same point ids on
    day one and on day N — idempotency provable before any store exists.
    """
    return str(uuid.uuid5(uuid.UUID(doc_id), chunk_hash))
