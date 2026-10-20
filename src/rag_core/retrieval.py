"""Retrieval adapters: the Qdrant Query API behind the `Retriever` protocol (ADR-0001).

Dense mode: ONE `client.query_points` call with the query text's dense named
vector (`dense`) against the configured collection — the `docs_active` alias by
default, so reads always follow the alias, never a model-named collection.
Hybrid mode: ONE call with a prefetch of BOTH named vectors — dense and the
client-side BM25 sparse (`sparse`) — fused with RRF whose k is config-named
(`retrieval.rrf_k`, sent as `{"rrf": {"k": ...}}`; the no-k fallback shape is
plain Qdrant RRF fusion). Prefetch limits are sized by `prefetch_multiplier`
(wide enough that fusion has real competition before the top_k cut).

Only the stored six-field payload (doc_id, doc_name, page, section_path,
chunk_hash, text) is requested from the store — nothing downstream needs more,
and the response's scores attach to the Chunks they belong to. Ordering is the
store's: position matters, names don't (the [n] prompt contract sits on top).

The client and embedder are seams: tests hand fakes (no Qdrant, no network);
production builds them from config (`retriever_from_config`, mirroring
`embeddings.embeddings_from_config`). Pipeline code consumes only the
`Retriever` protocol — the endpoint shape never leaks past this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from qdrant_client import models

from rag_core.ingest import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, collection_for_model
from rag_core.interfaces import Chunk, RetrievalMode

DEFAULT_TOP_K = 8
DEFAULT_PREFETCH_MULTIPLIER = 4
DEFAULT_RRF_K = 60


def _points(response: Any) -> Sequence[Any]:
    """The scored points of a `query_points` response, accepting dict or client object."""
    if isinstance(response, Mapping):
        return response.get("points") or []
    return getattr(response, "points", None) or []


def _scored_payload(point: Any) -> tuple[Any, float]:
    """(payload dict, score) of one scored point, dict- or object-shaped."""
    if isinstance(point, Mapping):
        return point.get("payload") or {}, float(point.get("score") or 0.0)
    return getattr(point, "payload", None) or {}, float(getattr(point, "score", 0.0) or 0.0)


def chunk_from_scored(point: Any) -> Chunk:
    """The Chunk of one scored point: the six payload fields + its retrieval score."""
    payload, score = _scored_payload(point)
    section_path = payload.get("section_path")
    return Chunk(
        doc_id=str(payload.get("doc_id")),
        doc_name=str(payload.get("doc_name")),
        page=int(payload.get("page") or 0),
        section_path=list(section_path) if section_path else [],
        chunk_hash=str(payload.get("chunk_hash") or ""),
        text=str(payload.get("text") or ""),
        score=score,
    )


class QdrantRetriever:
    """The `Retriever` over one Qdrant collection (an alias is queried like one).

    `embedder` carries BOTH vector kinds for the query text (the configured
    composite `Embeddings`: dense from the endpoint, BM25 sparse client-side);
    `client` is the qdrant-client instance both modes query through.
    """

    def __init__(
        self,
        client: Any,
        embedder: Any,
        *,
        collection: str,
        top_k: int = DEFAULT_TOP_K,
        prefetch_multiplier: int = DEFAULT_PREFETCH_MULTIPLIER,
        rrf_k: int | None = DEFAULT_RRF_K,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.top_k = max(1, int(top_k))
        self.prefetch_multiplier = max(1, int(prefetch_multiplier))
        self.rrf_k = int(rrf_k) if rrf_k else None

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "dense",
        top_k: int | None = None,
    ) -> list[Chunk]:
        """Query the collection in `mode`; return ordered Chunks, score attached.

        Stage-latency logging stays with the pipeline (the same rule holds for
        fakes and the real client); this method is a clean store call.
        """
        if mode not in ("dense", "hybrid"):  # the RetrievalMode contract, enforced loudly
            raise ValueError(f"unknown retrieval mode: {mode!r} (expected 'dense' or 'hybrid')")
        limit = max(1, int(top_k or self.top_k))
        (dense_vector,) = self.embedder.embed([query])
        if mode == "dense":
            response = self._query_dense(list(dense_vector), limit=limit)
        else:
            response = self._query_hybrid(query, dense_vector=list(dense_vector), limit=limit)
        return [chunk_from_scored(point) for point in _points(response)]

    def _query_dense(self, dense_vector: list[float], *, limit: int) -> Any:
        """Dense-only: one named-vector query, no prefetch."""
        return self.client.query_points(
            self.collection,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            limit=limit,
            with_payload=[
                "doc_id",
                "doc_name",
                "page",
                "section_path",
                "chunk_hash",
                "text",
            ],
        )

    def _query_hybrid(self, query: str, *, dense_vector: list[float], limit: int) -> Any:
        """Hybrid: dense + sparse prefetch fused with RRF (k config-named), one call."""
        (indices, values), = self.embedder.embed_sparse([query])
        prefetch_limit = limit * self.prefetch_multiplier
        return self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(
                    query=dense_vector, using=DENSE_VECTOR_NAME, limit=prefetch_limit
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=[int(index) for index in indices],
                        values=[float(value) for value in values],
                    ),
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                ),
            ],
            query=self._rrf_query(),
            limit=limit,
            with_payload=[
                "doc_id",
                "doc_name",
                "page",
                "section_path",
                "chunk_hash",
                "text",
            ],
        )

    def _rrf_query(self) -> Any:
        """The RRF fusion query: k-explicit (`{"rrf": {"k": ...}}`) when configured,
        otherwise the plain RRF fusion query the client names exactly."""
        if self.rrf_k:
            return models.RrfQuery(rrf=models.Rrf(k=self.rrf_k))
        return models.FusionQuery(fusion=models.Fusion.RRF)


def retriever_from_config(
    config: Mapping[str, Any], *, client: Any = None, embedder: Any = None
) -> QdrantRetriever:
    """The `Retriever` the config describes: reads through `store.alias` by default.

    Provider details live only here (ADR-0001): store url/alias, retrieval
    top_k/prefetch_multiplier/rrf_k, and the query embedder built from the
    `embeddings` block (dense from the endpoint, BM25 sparse client-side).
    With an alias unset the model-named collection is the fallback read path.
    Client and embedder injection bypasses the constructors (tests, wrappers).
    """
    from qdrant_client import QdrantClient

    from rag_core import embeddings

    store_block = config["store"]
    retrieval_block = config.get("retrieval") or {}
    collection = str(
        store_block.get("alias") or collection_for_model(str(config["embeddings"]["model"]))
    )
    return QdrantRetriever(
        client if client is not None else QdrantClient(url=str(store_block["url"]), timeout=300),
        embedder if embedder is not None else embeddings.embeddings_from_config(config),
        collection=collection,
        top_k=int(retrieval_block.get("top_k") or DEFAULT_TOP_K),
        prefetch_multiplier=int(
            retrieval_block.get("prefetch_multiplier") or DEFAULT_PREFETCH_MULTIPLIER
        ),
        rrf_k=(int(retrieval_block["rrf_k"]) if retrieval_block.get("rrf_k") else None),
    )
