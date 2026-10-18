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
