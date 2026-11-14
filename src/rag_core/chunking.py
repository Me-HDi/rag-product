"""Chunk building for Filings and the point identity that makes ingestion idempotent.

Identity composition (all uuid5 under namespaces frozen once, stable across processes
and runs):

- `doc_id`: uuid5 of the doc_name under the namespace frozen below. A uuid4 was drawn
  once out of band into `DOC_ID_NAMESPACE` and is never regenerated; it exists only so
  uuid5(name) has a namespace — it is not a secret and carries no semantics.
- `chunk_hash`: content identity (sha256 hex) over doc_name + section_path + chunk text;
  the same chunk forever means the same hash, wherever and whenever it was (re)built.
- `point_id`: uuid5 under the doc_id itself (namespace = doc_id's UUID value) over the
  chunk_hash, so a store key for (filing, chunk) is derivable without any store.

Chunk text must be assembled exclusively by `assemble_chunk_text` — the single
enrichment point where the contextual header (doc_name + headings path) is
prepended ahead of the chunker's own text.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.hierarchical_chunker import DocChunk
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from huggingface_hub import constants as hub_constants

from rag_core.interfaces import Chunk
from rag_core.logging_setup import log_stage
from rag_core.parsing import ParsedFiling, served_page

# Frozen-once namespace for uuid5 identities derived from doc_names (documented above).
DOC_ID_NAMESPACE = uuid.UUID("7567881f-c688-4298-ac68-6e2729bd4217")

# Docling's default token budget per chunk (its default tokenizer runs the same 512).
# The ACTIVE embedding model supplies the tokenizer; its own context is a retrieval
# granularity concern, not a chunking one. Config-overridable as
# `embeddings.chunk_max_tokens` (base.yaml default = this constant); the constant is
# also the fallback the callers resolve against when config carries nothing.
CHUNK_MAX_TOKENS = 512

# Tiktoken registry names the resolver dispatches to docling-core's
# OpenAITokenizer (resolved once per (encoding, budget)). The active embedding
# model names the tokenizer via config (`embeddings.tokenizer`): OpenAI
# text-embedding-3-* models are cl100k_base — a tiktoken encoding, NOT an HF hub
# tokenizer — while HF-native models fall back to HuggingFaceTokenizer.
_TIKTOKEN_ENCODINGS = frozenset(
    {"cl100k_base", "o200k_base", "o200k_harmony", "p50k_base", "p50k_edit", "r50k_base"}
)


def is_tiktoken_encoding(name: str) -> bool:
    """Whether a tokenizer spec names a tiktoken registry encoding (vs an HF hub id)."""
    return name in _TIKTOKEN_ENCODINGS


@lru_cache(maxsize=8)
def tiktoken_tokenizer(encoding_name: str, max_tokens: int) -> BaseTokenizer:
    """docling-core's OpenAITokenizer over one tiktoken encoding, resolved ONCE.

    `tiktoken.get_encoding` downloads the BPE blob on first use and caches it
    locally afterwards; the lru_cache keeps each (encoding, budget) pair at one
    instance per process, so chunking never re-resolves mid-run.
    """
    import tiktoken
    from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

    return OpenAITokenizer(
        tokenizer_name=encoding_name,
        tokenizer=tiktoken.get_encoding(encoding_name),
        max_tokens=max_tokens,
    )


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


def assemble_chunk_text(
    text: str,
    *,
    doc_name: str = "",
    section_path: Sequence[str] = (),
) -> str:
    """THE single enrichment point: every chunk text that enters a payload is built here.

    The payload text is the contextual header — the filing's doc_name and its
    headings path joined with " > " onto one line — then a blank line, then the
    Docling-serialized chunk text. The header grounds both retrieval and answering
    in WHERE the chunk sits (embeddings and numbered prompt sources both see it);
    an empty header (no doc_name and no headings) leaves the chunker's text
    verbatim. The header is prepended AFTER the chunker budgeted tokens, so a
    chunk's payload text runs a few tokens over the chunker's own budget — the
    header is a doc_name plus a headings path, tens of tokens at most against the
    configured chunk budget. `build_chunks` is the package's only caller
    (structurally guarded by a test).
    """
    context_line = " > ".join(part for part in (doc_name, *section_path) if part)
    if not context_line:
        return text
    return f"{context_line}\n\n{text}"


def resolve_embedding_tokenizer(
    embedding_tokenizer: str | BaseTokenizer,
    *,
    max_tokens: int = CHUNK_MAX_TOKENS,
) -> BaseTokenizer:
    """The chunker's tokenizer: the ACTIVE embedding model's (config-named spec).

    Three shapes, resolved once each:
    - a base tokenizer object already prepared (offline tests pass stand-ins);
    - a tiktoken encoding name (e.g. `cl100k_base`, what OpenAI
      text-embedding-3-small actually tokenizes with) -> OpenAITokenizer;
    - anything else is an HF hub tokenizer id (e.g. `BAAI/bge-m3`) -> downloads
      into the local HF cache on first resolution (expected and allowed to take
      a while; afterwards it resolves from that cache).

    `max_tokens` is the per-chunk token budget the tokenizer carries
    (`embeddings.chunk_max_tokens` in config; defaults to CHUNK_MAX_TOKENS).
    """
    if isinstance(embedding_tokenizer, BaseTokenizer):
        return embedding_tokenizer
    if is_tiktoken_encoding(embedding_tokenizer):
        return tiktoken_tokenizer(embedding_tokenizer, max_tokens)
    return HuggingFaceTokenizer.from_pretrained(embedding_tokenizer, max_tokens=max_tokens)


def hf_hub_cache_dir() -> Path | None:
    """The local HF hub cache directory, or None when no cache is configured."""
    return getattr(hub_constants, "default_cache_path", None)


def hf_tokenizer_cached(model_name: str) -> bool:
    """Whether the model's tokenizer snapshot is already present in the local HF cache.

    The offline gate for chunking tests: when the cache lacks the model, a resolution
    would hit the network, so the smoketest skips instead (the acceptance demo warms
    the cache; a bare CI clone stays network-free).
    """
    hub_dir = hf_hub_cache_dir()
    if hub_dir is None:
        return False
    snapshot_root = Path(hub_dir) / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not snapshot_root.is_dir():
        return False
    return any(
        snapshot.is_dir() and any(snapshot.iterdir()) for snapshot in snapshot_root.iterdir()
    )


def build_chunks(
    parsed_filing: ParsedFiling,
    *,
    embedding_tokenizer: str | BaseTokenizer,
    chunk_max_tokens: int = CHUNK_MAX_TOKENS,
) -> list[Chunk]:
    """Chunk a parsed Filing with Docling's HybridChunker into full-payload Chunks.

    Every chunk carries the six contractual fields: doc_id (uuid5 of the doc_name),
    doc_name, served page (1-indexed, from Docling provenance through `served_page`),
    section_path (the Docling headings path of the chunk, list[str]), chunk_hash
    (content identity over doc_name + section_path + text), and text (built only by
    `assemble_chunk_text`). The token budget of the chunker is `chunk_max_tokens`
    (config `embeddings.chunk_max_tokens`; defaults to CHUNK_MAX_TOKENS).
    """
    started = time.perf_counter()
    doc_id_value = doc_id(parsed_filing.doc_name)
    chunker = HybridChunker(
        tokenizer=resolve_embedding_tokenizer(
            embedding_tokenizer, max_tokens=chunk_max_tokens
        )
    )

    chunks: list[Chunk] = []
    for docling_chunk in chunker.chunk(parsed_filing.document):
        assert isinstance(docling_chunk, DocChunk)
        section_path: list[str] = list(docling_chunk.meta.headings or [])
        pages = sorted(
            {
                served_page(provenance.page_no)
                for item in docling_chunk.meta.doc_items
                for provenance in item.prov
            }
        )
        text = assemble_chunk_text(
            docling_chunk.text,
            doc_name=parsed_filing.doc_name,
            section_path=section_path,
        )
        chunks.append(
            Chunk(
                doc_id=doc_id_value,
                doc_name=parsed_filing.doc_name,
                page=pages[0],  # the earliest served page the chunk's provenance reaches
                section_path=section_path,
                chunk_hash=chunk_hash(parsed_filing.doc_name, section_path, text),
                text=text,
            )
        )

    log_stage(
        "chunk",
        (time.perf_counter() - started) * 1000,
        doc_name=parsed_filing.doc_name,
        chunks=len(chunks),
        tokenizer=get_tokenizer_name(embedding_tokenizer),
        max_tokens=chunk_max_tokens,
    )
    return chunks


def get_tokenizer_name(embedding_tokenizer: str | BaseTokenizer) -> str:
    """A loggable name for whatever tokenizer resolved the ACTIVE embedding model."""
    if isinstance(embedding_tokenizer, BaseTokenizer):
        return type(embedding_tokenizer).__name__
    return embedding_tokenizer
