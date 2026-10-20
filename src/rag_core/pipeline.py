"""The answering pipeline: retrieve → (rerank) → prompt → generate → cite/sufficiency.

`answer(question, config)` is the spec's PLAIN CALLABLE — no CLI assumptions, so a
future API or service wraps it directly. Components arrive behind the small
interfaces of ADR-0001 (Retriever/LLM/Reranker) built from config by default;
tests and future wrappers inject fakes through the keyword seams (spec Testing
Decisions: the single integration seam runs on in-process fakes — a fake
Retriever with canned Chunks, a fake LLM that captures the prompt it receives).

Stage logging follows the ticket-01 conventions: one JSONL record per stage —
`retrieve`, `rerank` (only when the stage ran), `generate` — with latency and
the retrieved doc/page ids. Records are emitted through the stage logger; the
CLI attaches a per-run file under `results/ask/`.

Retrieval mode and top-k come from config, per-call overridable (spec user
stories 13/14). The rerank stage is gated by `reranker.enabled` (false by
default) and can be forced for one call (`rerank=True` — the CLI's --rerank) or
suppressed (`rerank=False`), never silently assumed. Zero retrieved sources do
NOT spend a generation request: the exact insufficiency statement is the
answer, deterministically.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_core import llm as llm_module
from rag_core import prompts
from rag_core import reranker as reranker_module
from rag_core import retrieval as retrieval_module
from rag_core.interfaces import Chunk
from rag_core.logging_setup import log_stage

DEFAULT_TOP_K = 8


@dataclass(frozen=True)
class Answer:
    """One asking run's full outcome: text, mechanical citations, sources, timings.

    The model's text comes back verbatim — nothing here rewrites or sanitizes
    it; the insufficiency escape is DETECTED via the shared prompt phrase,
    never guessed from the flavor of wording.
    """

    question: str
    answer: str
    insufficient: bool  # the exact insufficiency phrase, or the zero-source shortcut
    citations: list[dict]  # mechanical [n] → (rank, doc_name, served page, chunk_hash)
    sources: list[dict]  # the numbered sources as sent: rank, score, full provenance
    mode: str
    top_k: int
    reranked: bool
    config: str | None
    model: str
    timings: dict[str, float | None] = field(default_factory=dict)


def _source_record(rank: int, chunk: Chunk) -> dict:
    """One numbered source as the artifacts record it — the rank IS the [n] marker."""
    return {
        "rank": rank,
        "score": chunk.score,
        "doc_name": chunk.doc_name,
        "page": chunk.page,
        "section_path": list(chunk.section_path),
        "chunk_hash": chunk.chunk_hash,
        "text": chunk.text,
    }


def doc_page_records(chunks: Sequence[Chunk]) -> list[dict]:
    """The rank/doc/page triples stage logs carry (the retrieved doc/page ids)."""
    return [
        {"rank": rank, "doc_name": chunk.doc_name, "page": chunk.page}
        for rank, chunk in enumerate(chunks, start=1)
    ]


def answer(
    question: str,
    config: Mapping[str, Any],
    *,
    retriever: Any | None = None,
    reranker: Any | None = None,
    llm: Any | None = None,
    mode: str = "dense",
    top_k: int | None = None,
    rerank: bool | None = None,
) -> Answer:
    """Retrieve, (rerank), prompt, generate — and return the cited Answer.

    `rerank` is the stage gate: None follows `reranker.enabled` (off by
    default), True forces the stage for this call, False suppresses it even
    when config enables it. Sources number the chunks in the order retrieval
    (and the optional rerank) left them; citations map [n] to that order
    mechanically.
    """
    config_name = getattr(config, "name", None)
    retrieval_block = config.get("retrieval") or {}
    reranker_block = config.get("reranker") or {}
    effective_top_k = max(1, int(top_k or (retrieval_block.get("top_k") or DEFAULT_TOP_K)))
    engine = retriever if retriever is not None else retrieval_module.retriever_from_config(config)

    # -- retrieve: the store query (ONE call, dense or hybrid fused)
    started = time.perf_counter()
    chunks = list(engine.retrieve(question, mode=mode, top_k=effective_top_k))
    retrieve_ms = (time.perf_counter() - started) * 1000
    log_stage(
        "retrieve",
        retrieve_ms,
        config=config_name,
        mode=mode,
        top_k=effective_top_k,
        retrieved=doc_page_records(chunks),
    )

    # -- no sources: the deterministic insufficiency escape, zero request spent
    if not chunks:
        log_stage("generate", 0.0, config=config_name, model="", skipped="no sources retrieved")
        return Answer(
            question=question,
            answer=prompts.INSUFFICIENCY_STATEMENT,
            insufficient=True,
            citations=[],
            sources=[],
            mode=mode,
            top_k=effective_top_k,
            reranked=False,
            config=config_name,
            model="",
            timings={"retrieve_ms": retrieve_ms, "rerank_ms": None, "generate_ms": 0.0},
        )

    # -- rerank: gated by config (off by default), forceable per call, never assumed
    rerank_requested = bool(rerank) if rerank is not None else bool(reranker_block.get("enabled"))
    rerank_ms: float | None = None
    reranked = False
    if rerank_requested:
        engine_reranker = (
            reranker
            if reranker is not None
            else (
                reranker_module.tei_reranker_from_config(config)
                if reranker_block.get("base_url")
                else None
            )
        )
        if engine_reranker is not None:
            started = time.perf_counter()
            chunks = list(engine_reranker.rerank(question, chunks))
            rerank_ms = (time.perf_counter() - started) * 1000
            reranked = True
            log_stage(
                "rerank",
                rerank_ms,
                config=config_name,
                reranked=len(chunks),
                rerank_order=doc_page_records(chunks),
            )
        else:  # a forced call with no block configured — report, never guess an engine
            log_stage("rerank", 0.0, config=config_name, skipped="no reranker configured")

    # -- prompt + generate: the LLM receives the numbered-sources prompt verbatim
    prompt = prompts.build_prompt(question, chunks)
    generator = llm if llm is not None else llm_module.serving_llm_from_config(config)
    started = time.perf_counter()
    text = generator.complete(prompt)
    generate_ms = (time.perf_counter() - started) * 1000
    model_name = str(getattr(generator, "model", "") or "")
    log_stage(
        "generate",
        generate_ms,
        config=config_name,
        model=model_name,
        prompt_chars=len(prompt),
        answer_chars=len(text),
    )

    return Answer(
        question=question,
        answer=text,
        insufficient=prompts.is_insufficient(text),
        citations=prompts.citations(text, chunks),
        sources=[_source_record(rank, chunk) for rank, chunk in enumerate(chunks, start=1)],
        mode=mode,
        top_k=effective_top_k,
        reranked=reranked,
        config=config_name,
        model=model_name,
        timings={"retrieve_ms": retrieve_ms, "rerank_ms": rerank_ms, "generate_ms": generate_ms},
    )
