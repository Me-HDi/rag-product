"""Prompt construction: numbered sources, [n] citations, numeric + insufficiency rules.

A pure function of (question, retrieved Chunks) — no LLM, no network, no imports
beyond the Chunks themselves (prompt building is a seam that tests call
directly). Sources are the passed chunks in RANK order — the order retrieval
(and the optional rerank) handed them over — numbered [1]..[n] positionally.

That positional numbering is what makes citations mechanical: an answer's [n]
marker maps to rank n in the SAME list the prompt numbered, so `citations()`
resolves marker → (rank, doc_name, served page, chunk_hash) without any model
cooperation beyond emitting the right number. Markers pointing past the
numbered sources are NOT fabricable references and are dropped, never guessed
into a chunk.

The prompt instructs exactly the spec's behaviors: answer only from the
numbered sources, cite claims as [n], state units and a brief calculation for
numeric questions, reply with the exact insufficiency statement when the
sources don't support an answer, and write in English. The same statement
(`INSUFFICIENCY_STATEMENT`) is what `is_insufficient()` detects back out of an
answer — prompt and detector share one phrase, so the escape path is mechanical.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag_core.interfaces import Chunk

# The exact reply the prompt demands when the sources don't support an answer.
# Shared phrase + detector below: the insufficiency path stays deterministic.
INSUFFICIENCY_STATEMENT = (
    "The sources do not contain sufficient information to answer this question."
)

# The [n] citation marker: the prompt's citation contract read back out of an
# answer. ONE owner (CODING_STANDARDS.md, "One owner per shape"): `citations`
# reads a marker's number from it, and the deterministic scorer strips markers
# before reading numbers (a marker is a mechanical reference, never a claim).
CITATION_MARKERS = re.compile(r"\[(\d+)\]")

PROMPT_TEMPLATE = """You answer a question using ONLY the numbered filing sources below.

Rules:
1. Use ONLY the numbered sources — no outside knowledge, nothing from memory.
2. Cite each claim with the [n] number of the source it came from
   (n is the source's leading number in the numbered list below).
3. For a numeric answer, state the units and give a brief calculation
   showing how the number derives from the sources.
4. If the sources do not support an answer, reply with EXACTLY this sentence and nothing else:
   {insufficiency}
5. Write the answer in English.

Question: {question}

Sources:
{sources}"""


def format_source_line(rank: int, chunk: Chunk) -> str:
    """One numbered source: its rank, doc_name, served page and full text.

    The [n] leading marker is the citation contract — answers' [n] markers map
    back to ranks of this list mechanically (see `citations`).
    """
    path = " > ".join(chunk.section_path) if chunk.section_path else "-"
    return f"[{rank}] ({chunk.doc_name}, served page {chunk.page}, section: {path})\n{chunk.text}"


def numbered_sources(chunks: Sequence[Chunk]) -> str:
    """The numbered sources block: one block per chunk, rank order = [n] order."""
    return "\n\n".join(
        format_source_line(rank, chunk) for rank, chunk in enumerate(chunks, start=1)
    )


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    """The full generation prompt for a question over its numbered sources.

    Pure text in / text out — with zero sources the numbered list is empty and
    the insufficiency rule still stands, so the prompt stays contract-complete
    even then (the pipeline never spends a request on an empty source list).
    """
    return PROMPT_TEMPLATE.format(
        question=question,
        sources=numbered_sources(chunks),
        insufficiency=INSUFFICIENCY_STATEMENT,
    )


def citation_numbers(answer: str) -> list[int]:
    """The [n] markers in the answer text — first-appearance order, deduplicated."""
    numbers: list[int] = []
    for match in CITATION_MARKERS.finditer(answer):
        number = int(match.group(1))
        if number not in numbers:
            numbers.append(number)
    return numbers


def citations(answer: str, chunks: Sequence[Chunk]) -> list[dict]:
    """The mechanical [n] → source mapping: marker n IS rank n in the numbered list.

    Returns one entry per distinct valid marker, in first-appearance order, each
    resolving to the source rank n (chunks[n-1]) with its doc_name, served page
    and chunk_hash. Markers past the numbered list are unsupported constructions
    (a model may not invent sources) — dropped, never mapped to a guess. No LLM
    is involved anywhere in this mapping.
    """
    resolved: list[dict] = []
    for number in citation_numbers(answer):
        if 1 <= number <= len(chunks):
            chunk = chunks[number - 1]
            resolved.append(
                {
                    "n": number,
                    "doc_name": chunk.doc_name,
                    "page": chunk.page,
                    "chunk_hash": chunk.chunk_hash,
                }
            )
    return resolved


def is_insufficient(answer: str) -> bool:
    """Whether the answer IS the declared insufficiency escape (the shared phrase)."""
    return INSUFFICIENCY_STATEMENT.casefold() in answer.casefold()
