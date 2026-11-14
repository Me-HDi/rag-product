"""Store: Qdrant collection naming, bootstrap, idempotent ingest, alias control.

One Qdrant collection per embedding model, named by a sanitized
`docs_<embedding-model>_v1` pattern (spec Implementation Decisions): the active
model names the collection, the `docs_active` alias stands over it, and a
successful full ingest publishes the alias onto it and prunes points of Filings
no longer in the doc-selection list.

Pipeline shape, kept client-agnostic so tests run it against a fake client
seam (spec Testing Decisions; the acceptance runbook proves the store-facing
behaviors against the live stack):

    parse (cache) → chunk → embed (dense + sparse) → upsert → alias publish, prune

Point identity comes from `chunking.point_id(doc_id, chunk_hash)` — deterministic
uuid5 — so a re-ingest overwrites the same point ids instead of duplicating
them: run-twice is duplicate-proven by construction, verified by point counts.

Stale deletion semantics: deletion fires ONLY when the run covers the FULL
doc-selection list. A limited ingest (`--limit N`: the first N Filings of the
list) NEVER deletes anything — a partial run does not redefine the corpus, it
builds the first slice of it, and pruning there would delete Filings whose
ingest is merely deferred. (The worker exposes an explicit `--prune` override
for an intent-to-shrink run after a `--limit` slice.)

Stage logging follows the spec: one JSON line per stage with latency and
counts — `fetch` (worker-side), `parse` (per Filing, via the cache), `chunk`,
`embed`, `upsert`, `alias`, `delete`, and a final `ingest` summary record.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import models

from rag_core import chunking, embeddings, parsing
from rag_core.interfaces import Chunk
from rag_core.logging_setup import log_stage

# The stable alias the application reads through (spec Implementation Decisions).
DOCS_ACTIVE_ALIAS = "docs_active"

# Named vectors of the milestone collections: dense cosine + BM25-sparse (IDF).
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# The collection-suffix version pin of the `docs_<model>_v1` pattern.
COLLECTION_VERSION_SUFFIX = "_v1"

DEFAULT_UPSERT_BATCH_SIZE = 64  # points per upsert call


def collection_for_model(embedding_model: str) -> str:
    """The collection name for one embedding model: `docs_<model>_v1`, sanitized.

    Lowercased, every run of non-alphanumeric characters becomes one `_`
    (`BAAI/bge-m3` → `docs_baai_bge_m3_v1`), so HF model names of any shape map
    to legal Qdrant collection names without a lookup table.
    """
    sanitized = re.sub(r"[^a-z0-9]+", "_", embedding_model.strip().lower())
    return f"docs_{sanitized.strip('_')}{COLLECTION_VERSION_SUFFIX}"


def ensure_collection(
    client: Any,
    collection: str,
    *,
    dimensions: int,
    sparse_idf: bool = True,
) -> bool:
    """Create the named-vector collection if missing; an existing one is a verify no-op.

    `dense` = VectorParams(size, cosine), `sparse` = SparseVectorParams — with
    the IDF modifier when the sparse model wants it (`Qdrant/bm25` does, the
    verified fastembed fact). Running bootstrap before every ingest is safe:
    idempotency starts at collection creation.
    """
    started = time.perf_counter()
    if client.collection_exists(collection):
        log_stage("ensure_collection", _ms(started), collection=collection, created=False)
        return False
    client.create_collection(
        collection,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=dimensions, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF if sparse_idf else models.Modifier.NONE
            )
        },
    )
    log_stage(
        "ensure_collection",
        _ms(started),
        collection=collection,
        created=True,
        dimensions=dimensions,
        sparse_idf=sparse_idf,
    )
    return True


def point_payload(chunk: Chunk) -> dict:
    """The six-field payload contract: doc_id, doc_name, page, section_path, chunk_hash, text."""
    return {
        "doc_id": chunk.doc_id,
        "doc_name": chunk.doc_name,
        "page": chunk.page,
        "section_path": list(chunk.section_path),
        "chunk_hash": chunk.chunk_hash,
        "text": chunk.text,
    }


def build_points(
    chunks: Sequence[Chunk],
    *,
    dense_vectors: Sequence[Sequence[float]],
    sparse_vectors: Sequence[tuple[Sequence[int], Sequence[float]]],
) -> list[Any]:
    """PointStructs pairing each Chunk with its dense + sparse named vectors.

    The point id is `chunking.point_id(doc_id, chunk_hash)`: rebuilt chunks with
    the same content land on the same id forever, which is what makes a re-run
    an overwrite instead of a duplicate.
    """
    points: list[Any] = []
    for chunk, dense, (indices, values) in zip(chunks, dense_vectors, sparse_vectors):
        points.append(
            models.PointStruct(
                id=chunking.point_id(chunk.doc_id, chunk.chunk_hash),
                vector={
                    DENSE_VECTOR_NAME: list(dense),
                    SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=[int(index) for index in indices],
                        values=[float(value) for value in values],
                    ),
                },
                payload=point_payload(chunk),
            )
        )
    return points


def upsert_points(
    client: Any,
    collection: str,
    points: Sequence[Any],
    *,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    wait: bool = True,
) -> int:
    """Upsert points in batches (`wait=True` so a stage's latency includes the store); count."""
    written = 0
    for start in range(0, len(points), batch_size):
        batch = list(points[start : start + batch_size])
        client.upsert(collection, points=batch, wait=wait)
        written += len(batch)
    return written


def count_points(client: Any, collection: str) -> int:
    """The exact stored point count of a collection — the idempotency proof's probe.

    A collection that does not exist yet counts as 0: run records carry
    `point_count_before` for FIRST runs too, and the bootstrap has not happened.
    """
    if not client.collection_exists(collection):
        return 0
    return int(client.count(collection, exact=True).count)


def _normalize_alias_entries(response: Any) -> Sequence[Any]:
    """The alias entries of a `get_aliases` answer, accepting the client model or a dict."""
    if isinstance(response, Mapping):
        return response.get("aliases", [])
    return getattr(response, "aliases", [])


def _alias_pairs(client: Any) -> list[tuple[str, str]]:
    """The (alias_name, collection_name) pairs the client reports for all collections."""
    pairs: list[tuple[str, str]] = []
    for entry in _normalize_alias_entries(client.get_aliases()):
        if isinstance(entry, Mapping):
            pairs.append((str(entry["alias_name"]), str(entry["collection_name"])))
        else:
            pairs.append((str(entry.alias_name), str(entry.collection_name)))
    return pairs


def alias_target(client: Any, alias: str = DOCS_ACTIVE_ALIAS) -> str | None:
    """The collection the alias currently stands over, or None when absent."""
    for alias_name, collection in _alias_pairs(client):
        if alias_name == alias:
            return collection
    return None


def active_collection(client: Any, embedding_model: str, *, alias: str = DOCS_ACTIVE_ALIAS) -> str:
    """THE collection reads go against: the alias target when set, the model's own otherwise."""
    return alias_target(client, alias) or collection_for_model(embedding_model)


def publish_alias(
    client: Any,
    collection: str,
    *,
    alias: str = DOCS_ACTIVE_ALIAS,
) -> str | None:
    """Point the alias at `collection`; return the previous target (None on first publish).

    One atomic alias-operation batch: the old alias deletion (when any) and the
    create go out together, so reads never stare at a missing alias mid-swap.
    Already-on-target is a genuine no-op — publishing is idempotent like the rest.
    """
    started = time.perf_counter()
    previous = alias_target(client, alias)
    operations: list[Any] = []
    if previous != collection:
        if previous is not None:
            operations.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias))
            )
        operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)
            )
        )
        client.update_collection_aliases(change_aliases_operations=operations)
    log_stage(
        "alias",
        _ms(started),
        alias=alias,
        collection=collection,
        previous=previous,
        changed=bool(operations),
    )
    return previous


def delete_stale_points(
    client: Any,
    collection: str,
    *,
    present_doc_names: Sequence[str],
) -> None:
    """Delete every point whose doc_name is NOT in `present_doc_names`.

    The selector is a filter, so whatever Filings once were in the corpus and
    are no longer on the doc-selection list match the deletion. `(Filter-based
    deletion does not echo a per-point count; the live point count is observed
    through `client.count()` around the run — the acceptance proof.)`
    """
    started = time.perf_counter()
    doc_names = sorted(set(present_doc_names))
    selector = models.FilterSelector(
        filter=models.Filter(
            must_not=[
                models.FieldCondition(key="doc_name", match=models.MatchAny(any=doc_names))
            ]
        )
    )
    client.delete(collection, points_selector=selector)
    log_stage(
        "delete",
        _ms(started),
        collection=collection,
        present_doc_names=len(doc_names),
    )


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


@dataclass
class IngestReport:
    """What one ingest run did: counts and outcomes the CLI and logs build on."""

    collection: str
    filings: int = 0
    parsed_ok: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    cached_parses: int = 0
    chunk_count: int = 0
    upserted_points: int = 0
    stale_pruned: bool = False
    alias_published: bool = False
    alias_previous: str | None = None


def ingest_playlist(
    client: Any,
    embedder: Any,
    playlist: Sequence[str],
    *,
    embedding_model: str,
    dimensions: int,
    full_list: bool,
    prune_stale: bool = False,
    chunk_tokenizer: str | Any | None = None,
    chunk_max_tokens: int = chunking.CHUNK_MAX_TOKENS,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    sparse_idf: bool = True,
    alias: str = DOCS_ACTIVE_ALIAS,
    parse: Callable[..., Any] | None = None,
    parse_config: Mapping[str, Any] | None = None,
) -> IngestReport:
    """The whole ingest path, in logged stages, over one playlist (full list or a slice).

    Stages: parse (the parse cache absorbs repeats; one failing Filing is a
    report, not a stop) → chunk (tokens budgeted against `chunk_tokenizer`,
    defaulting to the embedding model name, at the `chunk_max_tokens` per-chunk
    budget) → embed dense + sparse → upsert
    (deterministic point ids make a re-run an overwrite). A FULL, failure-free
    run then prunes points off the doc-selection list and publishes
    `docs_active` onto the collection; a limited (`--limit N`) run does
    NEITHER — partial ≠ intent to shrink (see the module docstring) — unless
    the operator passes `prune_stale` (the worker's `--prune`), the explicit
    intent-to-shrink escape hatch, which prunes but never re-points the alias.
    """
    started = time.perf_counter()
    collection = collection_for_model(embedding_model)
    parse_filing = parse or parsing.parse_filing
    report = IngestReport(collection=collection, filings=len(playlist))

    ensure_collection(client, collection, dimensions=dimensions, sparse_idf=sparse_idf)

    # -- parse (through the parse cache) and chunk, each Filing independently
    chunk_tokenizer = chunk_tokenizer or embedding_model
    parsed_filings: list[tuple[str, Any]] = []
    chunks_by_doc: dict[str, list[Chunk]] = {}
    parse_started = time.perf_counter()
    for doc_name in playlist:
        try:
            parsed = parse_filing(doc_name, parsing_config=parse_config)
            parsed_filings.append((doc_name, parsed))
            chunks_by_doc[doc_name] = chunking.build_chunks(
                parsed,
                embedding_tokenizer=chunk_tokenizer,
                chunk_max_tokens=chunk_max_tokens,
            )
        except Exception as error:  # one flaky Filing is a report, not a stop
            log_stage("parse", 0.0, doc_name=doc_name, error=f"{type(error).__name__}: {error}")
            report.failures.append(doc_name)
    report.parsed_ok = [doc_name for doc_name, _ in parsed_filings]
    report.cached_parses = sum(bool(parsed.cached) for _, parsed in parsed_filings)
    log_stage(
        "parse",
        _ms(parse_started),
        aggregate=True,
        filings=len(parsed_filings),
        cached=report.cached_parses,
        failures=report.failures,
    )

    # -- embed (dense + sparse) and upsert, per Filing (batched by the embedder config);
    # an embed or upsert failure is recorded per Filing and the run continues —
    # "one flaky Filing is a report, not a stop" holds for the embed stage too
    # (free-tier quota exhaustion lands here; failures gate prune and alias)
    for doc_name, _ in parsed_filings:
        chunks = chunks_by_doc[doc_name]
        try:
            # hosted responses carry usage fields — sum the delta for cost accounting
            dense_client = embeddings.dense_client(embedder)
            tokens_before = getattr(dense_client, "total_prompt_tokens", None)
            started_embed = time.perf_counter()
            dense_vectors = embedder.embed([chunk.text for chunk in chunks])
            sparse_vectors = embedder.embed_sparse([chunk.text for chunk in chunks])
            prompt_tokens = (
                getattr(dense_client, "total_prompt_tokens", tokens_before) - tokens_before
                if tokens_before is not None
                else None
            )
            cache_hits = getattr(embedder, "last_cache_hits", None)
            log_stage(
                "embed",
                _ms(started_embed),
                doc_name=doc_name,
                chunks=len(chunks),
                dense=len(dense_vectors),
                prompt_tokens=prompt_tokens,
                cache_hits=cache_hits,
            )
            points = build_points(
                chunks, dense_vectors=dense_vectors, sparse_vectors=sparse_vectors
            )
            started_upsert = time.perf_counter()
            written = upsert_points(client, collection, points, batch_size=upsert_batch_size)
            report.upserted_points += written
            report.chunk_count += len(chunks)
            log_stage(
                "upsert",
                _ms(started_upsert),
                doc_name=doc_name,
                points=written,
                collection=collection,
            )
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            log_stage("embed", 0.0, doc_name=doc_name, error=detail)
            report.failures.append(doc_name)

    # -- a full (or explicitly pruned), failure-free run: prune stale points first
    if (full_list or prune_stale) and not report.failures and parsed_filings:
        delete_stale_points(
            client, collection, present_doc_names=[doc for doc, _ in parsed_filings]
        )
        report.stale_pruned = True
    # -- a full, failure-free run additionally publishes the alias onto the collection
    if full_list and not report.failures and parsed_filings:
        report.alias_previous = publish_alias(client, collection, alias=alias)
        report.alias_published = report.alias_previous != collection

    log_stage(
        "ingest",
        _ms(started),
        collection=collection,
        filings=report.filings,
        parsed_ok=len(report.parsed_ok),
        cached_parses=report.cached_parses,
        chunk_count=report.chunk_count,
        upserted_points=report.upserted_points,
        stale_pruned=report.stale_pruned,
        alias_published=report.alias_published,
        failures=report.failures,
        full_list=full_list,
    )
    return report
