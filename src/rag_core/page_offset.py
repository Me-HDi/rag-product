"""The additive gold-page-offset mapping: gold (0-indexed) → served (1-indexed).

FinanceBench gold pages are published 0-indexed (whole range 0..303); served pages —
what Chunks carry and Citations show — are 1-indexed, straight from Docling provenance
(`parsing.served_page` pins that side). One additive adjustment maps between the two
worlds: `configs` carry `gold_page_offset` (default 1), and it is CONFIRMED EMPIRICALLY
by the `python -m apps.worker digest` probe before any page-based metric is trusted
(page-metric gating, spec Implementation Decisions).

`served_page()` here is the mapping of a gold page; nothing page-based may bypass it.
Out-of-range inputs are an explicit error, never a clamp: a wrong page must fail
loudly rather than quietly point at a neighboring page and contaminate a metric.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

QuestionRecord = Mapping  # a FinanceBench Question as stored in the eval set


def stride_sample_indices(count: int, k: int) -> list[int]:
    """`k` indices evenly spread across `0..count-1`, first and last inclusive.

    The digest's stride rule: pure floor arithmetic, no randomness — the same
    pool always yields the same sample. `count <= k` returns every index (the
    sample degrades to the whole pool rather than duplicating).
    """
    if count <= 0 or k <= 0:
        return []
    if count <= k:
        return list(range(count))
    if k == 1:
        return [0]
    return [i * (count - 1) // (k - 1) for i in range(k)]


def has_gold_page_zero(question: QuestionRecord) -> bool:
    """Whether any Evidence of the Question sits on gold page 0 (published 0-indexed)."""
    return any(
        int(entry.get("evidence_page_num", -1)) == 0 for entry in question["evidence"]
    )


def sample_digest_questions(
    questions: Iterable[QuestionRecord], cached_doc_names: Iterable[str], *, sample_size: int = 10
) -> list[QuestionRecord]:
    """The digest's deterministic sample: cached pool sorted by id, strided, page-0 anchored.

    Documented rules (unit-tested here):

    1. Pool = Questions whose own Filing (doc_name) has a parse-cache entry — the probe
       runs off the live corpus, so unsampled Filings would force a parse just to look.
    2. Sorted by `financebench_id`, then `stride_sample_indices` picks `sample_size`
       of them evenly. Any input order gives the same sample.
    3. Page-0 anchor: a sampled Question MUST sit on gold page 0 (the mapping's
       headline case). When the stride missed every page-0 Question in the pool,
       the first sorted page-0 Question backfills the LAST stride pick — the sample
       never grows past `sample_size` and the substitution is reported in the digest
       header, not silent.
    """
    cache = set(cached_doc_names)
    pool = sorted(
        (question for question in questions if str(question["doc_name"]) in cache),
        key=lambda question: str(question["financebench_id"]),
    )
    sampled = [pool[index] for index in stride_sample_indices(len(pool), sample_size)]
    if sampled and not any(has_gold_page_zero(q) for q in sampled):
        anchor = next((q for q in pool if has_gold_page_zero(q)), None)
        # a pool without any page-0 Question has no anchor to pull in (the digest
        # command reports that separately); here the sample stays the plain stride
        if anchor is not None and anchor not in sampled:
            sampled[-1] = anchor
            sampled = sorted(sampled, key=lambda question: str(question["financebench_id"]))
    return sampled


def served_page(gold_page: int, offset: int, *, page_count: int | None = None) -> int:
    """Map a gold page (0-indexed) to its served page (1-indexed): gold + offset.

    The behavior at the edges is explicit, not clamped:

    - `gold_page < 0` → `ValueError` (gold pages are 0-indexed; below that is no page).
    - the mapped result with `page_count` given must exist in 1..page_count, else
      `ValueError` — the max in-range gold page is `page_count - offset`
      (e.g. gold 10 with offset 1 is the last gold page of an 11-page Filing).
      Without `page_count` only the syntax of the mapping is checked, since page
      counts vary per Filing (gold pages range 0..303 globally).
    """
    if gold_page < 0:
        raise ValueError(f"gold pages are 0-indexed, got {gold_page}")
    mapped = gold_page + offset
    if page_count is not None and not 1 <= mapped <= page_count:
        raise ValueError(
            f"gold page {gold_page} + offset {offset} = served page {mapped} "
            f"is outside this filing's pages 1..{page_count}"
        )
    return mapped
