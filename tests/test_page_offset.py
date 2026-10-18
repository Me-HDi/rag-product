"""Gold-page-offset contracts: the mapping, the sample, the verdict, the rendering.

All seams here are pure functions — no network, no PDFs, no Docling parse. The
digest command (`python -m apps.worker digest`) is thin argv wiring over this
module, so the probe itself stays testable offline through canned page texts and
canned Question records (spec Testing Decisions: the mapping contract is one of
the pre-agreed pure-function test scopes).
"""

import pytest

from rag_core.page_offset import served_page


def test_gold_page_zero_maps_to_served_page_one_with_the_default_offset():
    """Gold pages are 0-indexed; served pages are 1-indexed: 0+offset=1 is THE spot."""
    assert served_page(0, 1) == 1


def test_mapping_is_additive_for_mid_range_gold_pages():
    assert served_page(22, 1) == 23
    assert served_page(51, 1) == 52
    assert served_page(303, 1) == 304


def test_mapping_respects_a_configured_offset_other_than_one():
    assert served_page(0, 2) == 2
    assert served_page(7, 0) == 7  # a probed hypothesis, not necessarily valid serving


def test_negative_gold_pages_are_an_error_not_a_clamp():
    """Out-of-range never clamps: a wrong page must fail loudly, not point at page 1."""
    with pytest.raises(ValueError):
        served_page(-1, 1)


def test_gold_page_at_and_beyond_the_last_page_of_a_filing():
    """With page_count known, the mapped page must exist; the max gold page maps inside."""
    assert served_page(10, 1, page_count=11) == 11  # gold max -> served max: in range
    with pytest.raises(ValueError):
        served_page(11, 1, page_count=11)  # would map past the last served page
