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


# --- sample selection: the digest's deterministic 10-Question sample -------------


def make_question(fid: str, doc_name: str, gold_pages: list[int]) -> dict:
    """A minimal Question record shaped like the eval-set records (evidence[] included)."""
    return {
        "financebench_id": fid,
        "doc_name": doc_name,
        "question_type": "domain-relevant",
        "evidence": [
            {"doc_name": doc_name, "evidence_page_num": page}
            for page in gold_pages
        ],
    }


DOC_A, DOC_B = "DOC_A", "DOC_B"  # the two cached Filings of the canned pool


def test_stride_sample_is_evenly_spread_and_deterministic():
    """Same pool, same sample always — golden-spread for a canned 46-Question pool."""
    from rag_core.page_offset import stride_sample_indices

    assert stride_sample_indices(46, 10) == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    assert stride_sample_indices(46, 10) == stride_sample_indices(46, 10)


def test_stride_sample_indices_handle_the_small_pools():
    from rag_core.page_offset import stride_sample_indices

    assert stride_sample_indices(0, 10) == []
    assert stride_sample_indices(3, 10) == [0, 1, 2]  # pool smaller than k: everything
    assert stride_sample_indices(5, 1) == [0]


def test_sample_takes_cached_pool_sorted_by_id_and_strides_it():
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question(f"id{n:05d}", DOC_A if n % 2 else DOC_B, [n])
        for n in range(13)
    ]
    sample = sample_digest_questions(pool, (DOC_A, DOC_B), sample_size=10)

    assert [q["financebench_id"] for q in sample] == [
        "id00000", "id00001", "id00002", "id00004", "id00005",
        "id00006", "id00008", "id00009", "id00010", "id00012",
    ]


def test_sample_input_order_never_matters():
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question(f"id{n:05d}", DOC_A if n % 2 else DOC_B, [n + 3])
        for n in range(13)
    ]
    reference = sample_digest_questions(pool, (DOC_A, DOC_B))

    shuffled = list(reversed(pool))
    assert sample_digest_questions(shuffled, (DOC_A, DOC_B)) == reference


def test_sample_anchor_guarantees_a_gold_page_zero_question():
    """At least one sampled Question must sit on gold page 0: the first sorted
    page-0 pool Question backfills the LAST stride pick when the stride missed it.
    """
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question(f"id{n:05d}", DOC_B if n % 2 else DOC_A, [n + 3])
        for n in range(13)
    ]
    pool.append(make_question("id00007b", DOC_A, [12, 0]))  # page-0 question, mid-list

    sample = sample_digest_questions(pool, (DOC_A, DOC_B), sample_size=10)

    with_gold_zero = [q for q in sample if any(e["evidence_page_num"] == 0 for e in q["evidence"])]
    assert len(sample) == 10
    assert [q["financebench_id"] for q in with_gold_zero] == ["id00007b"]
    # the anchor (id00007b, pool index 8) IS a stride pick at n=14: the stride
    # already holds it, nothing is substituted:
    assert [q["financebench_id"] for q in sample] == [
        "id00000", "id00001", "id00002", "id00004", "id00005",
        "id00007", "id00007b", "id00009", "id00010", "id00012",
    ]


def test_sample_keeps_the_stride_intact_when_it_already_holds_a_page_zero():
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question(f"id{n:05d}", DOC_B if n % 2 else DOC_A, [n])
        for n in range(13)
    ]
    pool[9] = make_question("id00009", DOC_A, [0])  # stride pick itself is a page-0

    sample = sample_digest_questions(pool, (DOC_A, DOC_B), sample_size=10)

    assert [q["financebench_id"] for q in sample][-1] == "id00012"  # last pick kept
    assert any(
        e["evidence_page_num"] == 0
        for e in next(q for q in sample if q["financebench_id"] == "id00009")["evidence"]
    )


def test_sample_only_draws_questions_whose_filing_is_in_the_parse_cache():
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question("id00001", DOC_A, [3]),
        make_question("id00002", "DOC_UNPARSED", [0]),  # never eligible
        make_question("id00003", DOC_B, [0]),  # only page-0 Question available: sampled alone
    ]
    sample = sample_digest_questions(pool, (DOC_A, DOC_B), sample_size=10)

    assert [q["financebench_id"] for q in sample] == ["id00001", "id00003"]


def test_anchor_substitutes_the_last_stride_pick_when_the_stride_missed_page_zero():
    """A page-0 pool Question outside the stride backfills the LAST stride pick."""
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question(f"id{n:05d}", DOC_B if n % 2 else DOC_A, [n + 3])
        for n in range(13)
    ]
    pool.append(make_question("id00004c", DOC_A, [3, 0]))  # sorts at pool index 5: unpicked

    sample = sample_digest_questions(pool, (DOC_A, DOC_B), sample_size=5)

    assert len(sample) == 5  # never grows: the sample is the sample
    assert [q["financebench_id"] for q in sample] == [
        "id00000", "id00003", "id00004c", "id00005", "id00008",
    ]


def test_anchor_search_yields_nothing_gracefully_when_no_pool_question_sits_on_page_zero():
    from rag_core.page_offset import sample_digest_questions

    pool = [
        make_question(f"id{n:05d}", DOC_B if n % 2 else DOC_A, [n + 3])
        for n in range(13)
    ]

    sample = sample_digest_questions(pool, (DOC_A, DOC_B), sample_size=5)

    assert len(sample) == 5  # the plain stride, no crash — the digest reports the gap
