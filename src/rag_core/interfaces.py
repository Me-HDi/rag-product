"""The system's seams: provider-agnostic Protocols per ADR-0001 (no provider names in package code).

Adapters for concrete endpoints are wired later by config/env; pipeline code consumes only
these interfaces, so an endpoint swap is a config edit, never a refactor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

RetrievalMode = Literal["dense", "hybrid"]
SparseVector = tuple[Sequence[int], Sequence[float]]  # (indices, values)


@dataclass(frozen=True, slots=True)
class Chunk:
    """Unit of retrieval: the six-field ticket payload.

    doc_id (uuid5 of the doc_name), doc_name, served page (1-indexed, from Docling
    provenance), section_path (the Docling headings path, list[str]), chunk_hash
    (content identity), text. Retrieval may attach a score; it stays optional and is
    not part of the contract.
    """

    doc_id: str
    doc_name: str
    page: int  # served page (1-indexed), from parse provenance
    section_path: list[str]
    chunk_hash: str
    text: str
    score: float | None = None  # retrieval may attach a score; ordering is positional


@runtime_checkable
class LLM(Protocol):
    """Answer generation endpoint: prompt text in, answer text out."""

    def complete(self, prompt: str) -> str: ...


@runtime_checkable
class Embeddings(Protocol):
    """Embedding endpoint: texts in, dense vectors (and optionally sparse tuples) out."""

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def embed_sparse(self, texts: Sequence[str]) -> Sequence[SparseVector]: ...


@runtime_checkable
class Retriever(Protocol):
    """Query the active collection: query text and retrieval mode in, ordered Chunks out."""

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "dense",
        top_k: int | None = None,
    ) -> Sequence[Chunk]: ...


@runtime_checkable
class Reranker(Protocol):
    """Re-scoring stage: query plus candidates in, reordered candidates out."""

    def rerank(self, query: str, chunks: Sequence[Chunk]) -> Sequence[Chunk]: ...
