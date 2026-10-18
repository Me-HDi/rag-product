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


def make_question(
    fid: str, doc_name: str, gold_pages: list[int], *, page_texts: dict[int, str] | None = None
) -> dict:
    """A minimal Question record shaped like the eval-set records (evidence[] included)."""
    return {
        "financebench_id": fid,
        "doc_name": doc_name,
        "question_type": "domain-relevant",
        "evidence": [
            {"doc_name": doc_name, "evidence_page_num": page, **(
                {"evidence_text": page_texts[page]} if page_texts and page in page_texts else {}
            )}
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


# --- normalization + the verdict heuristic on canned page texts ------------------


def test_normalization_folds_case_and_collapses_whitespace():
    from rag_core.page_offset import normalize_text

    assert normalize_text("Common Stock,  Par Value $.01") == "common stock, par value $.01"
    assert normalize_text("MMM\r\n New\tYork") == "mmm new york"
    assert normalize_text("  ") == ""


def test_evidence_text_matching_inside_page_n_is_the_expected_verdict():
    from rag_core.page_offset import match_in_pages

    page_n = "Header line\nCommon Stock, Par Value $.01 Per Share MMM New York Stock Exchange"
    page_n1 = "totally different prose"

    assert match_in_pages("Common Stock,  Par Value $.01", "full page?", page_n, page_n1) == "N"


def test_match_in_pages_falls_back_to_the_full_page_evidence_text():
    """evidence_text is an excerpt; the full-page text is evidence too — either hits."""
    from rag_core.page_offset import match_in_pages

    page_n = "Cover page\nRegistrant 3M Company full text body"
    page_n1 = "next page  prose"

    # the excerpt misses, the full-page rendering IS the page text:
    assert match_in_pages("excerpt absent", page_n, page_n, page_n1) == "N"
    assert match_in_pages("excerpt absent", "next page prose", "nor here", page_n1) == "N+1"
    assert match_in_pages("absent", "also absent", page_n1, page_n1) == "none"


def test_evidence_matching_only_page_n1_is_the_contradiction_flag():
    """Evidence found only on N+1 says the CURRENT offset maps one page too high."""
    from rag_core.page_offset import match_in_pages

    assert match_in_pages("Nebraska Public Service?", "", "", "") == "none"
    assert (
        match_in_pages("only on the next page", "", "nor on N", "text only on the next page")
        == "N+1"
    )


def test_missing_page_text_and_absent_evidence_never_match():
    from rag_core.page_offset import match_in_pages

    assert match_in_pages("gold", "gold", "", "") == "none"


def test_question_matches_check_every_gold_page_at_n_and_n1():
    from rag_core.page_offset import question_matches

    question = make_question(
        "id00001",
        DOC_A,
        [22, 55],
        page_texts={22: "evidence 22 lives here", 55: "evidence 55 here"},
    )
    # served pages 23/24 (gold 22) and 56/57 (gold 55) under offset 1
    page_texts = {
        23: "evidence 22 lives here",
        24: "nope",
        56: "irrelevant",
        57: "evidence 55 here",
    }

    verdicts = question_matches(question, offset=1, page_texts=page_texts)

    assert verdicts == [
        {"gold_page": 22, "served_page": 23, "match": "N"},
        {"gold_page": 55, "served_page": 56, "match": "N+1"},
    ]


def test_question_matches_treats_a_page_beyond_the_parsed_document_as_a_gap():
    from rag_core.page_offset import question_matches

    question = make_question("id00001", DOC_A, [51], page_texts={51: "gold text"})
    verdicts = question_matches(question, offset=1, page_texts={52: "gold text"})

    assert verdicts == [{"gold_page": 51, "served_page": 52, "match": "N"}]
    assert question_matches(question, offset=1, page_texts={}) == [
        {"gold_page": 51, "served_page": 52, "match": "none"}
    ]


def test_overall_verdict_confirms_only_when_every_gold_page_hit_n():
    from rag_core.page_offset import overall_verdict

    all_hit_n = {
        "q1": [{"gold_page": 22, "served_page": 23, "match": "N"}],
        "q2": [{"gold_page": 0, "served_page": 1, "match": "N"}],
    }
    assert overall_verdict(all_hit_n) == "served = gold + 1 \u2713"


def test_overall_verdict_names_the_contradicting_questions():
    from rag_core.page_offset import overall_verdict

    mixed = {
        "q1": [{"gold_page": 22, "served_page": 23, "match": "N"}],
        "q2": [{"gold_page": 0, "served_page": 1, "match": "N+1"}],
        "q3": [{"gold_page": 51, "served_page": 52, "match": "none"}],
    }

    verdict = overall_verdict(mixed)

    assert "q1" not in verdict
    assert "q2" in verdict and "q3" in verdict
    assert "N+1" in verdict and "no match" in verdict


# --- digest block rendering: canned parse-cache entry + canned Question records ---


def unit_question_on_gold_page(gold_page: int, *, text: str) -> dict:
    """A canned Question pointing at the fixture Filing's canned parse-cache entry."""
    return {
        "financebench_id": "financebench_id_unit",
        "doc_name": "UNIT_2023_10K",
        "question_type": "domain-relevant",
        "evidence": [
            {
                "doc_name": "UNIT_2023_10K",
                "evidence_page_num": gold_page,
                "evidence_text": text[:40],
                "evidence_text_full_page": text,
            }
        ],
    }


def test_question_block_names_the_question_and_both_candidate_pages(unit_parsed_filing):
    from rag_core.page_offset import question_matches, render_question_block

    question = unit_question_on_gold_page(
        0, text="Cash and cash equivalents were 689 million dollars."
    )
    verdicts = question_matches(
        question,
        offset=1,
        page_texts={
            1: "Cash and cash equivalents were 689 million dollars.",
            2: "Net sales were 34000 million dollars.",
        },
    )

    block = render_question_block(
        question, offset=1, parsed_by_doc={"UNIT_2023_10K": unit_parsed_filing}, verdicts=verdicts
    )

    assert "### financebench_id_unit — UNIT_2023_10K (domain-relevant)" in block
    assert "gold page(s) (0-indexed): 0" in block
    assert "mapped served pages: N=1 (also printed: N+1=2)" in block
    assert "offset = 1" in block
    assert "verdict: gold pg 0 → N (matched on the mapped served page)" in block


def test_question_block_quotes_gold_evidence_beside_the_parsed_page_texts(unit_parsed_filing):
    from rag_core.page_offset import question_matches, render_question_block

    evidence = "Cash and cash equivalents."
    question = unit_question_on_gold_page(0, text=evidence)
    verdicts = question_matches(
        question, offset=1, page_texts={1: evidence, 2: "Net sales were 34000 million dollars."}
    )

    block = render_question_block(
        question, offset=1, parsed_by_doc={"UNIT_2023_10K": unit_parsed_filing}, verdicts=verdicts
    )

    assert "> Cash and cash equivalents." in block  # the gold evidence passage, quoted raw
    assert "> Balance Sheet" in block  # parsed page N (served 1), from the canned cache entry
    assert "> Cash and cash equivalents were 689 million dollars." in block
    assert "> Net sales were 34000 million dollars." in block  # parsed page N+1 (served 2)


def test_question_block_marks_a_page_beyond_the_parsed_document(unit_parsed_filing):
    from rag_core.page_offset import question_matches, render_question_block

    question = unit_question_on_gold_page(
        90, text="Cash and cash equivalents were 689 million dollars."
    )
    verdicts = question_matches(question, offset=1, page_texts={})

    block = render_question_block(
        question, offset=1, parsed_by_doc={"UNIT_2023_10K": unit_parsed_filing}, verdicts=verdicts
    )

    assert "mapped served pages: N=91 (also printed: N+1=92)" in block
    assert "served page 91 — beyond this Filing's 2 parsed pages:" in block
    assert "served page 92 — beyond this Filing's 2 parsed pages:" in block
    assert "verdict: gold pg 90 → none (no match among the candidate pages)" in block


def test_question_block_records_whether_the_parse_came_from_the_cache(unit_parsed_filing):
    import dataclasses

    from rag_core.page_offset import question_matches, render_question_block

    question = unit_question_on_gold_page(
        0, text="Cash and cash equivalents were 689 million dollars."
    )
    verdicts = question_matches(question, offset=1, page_texts={1: "Cash and cash equivalents..."})

    cached = dataclasses.replace(unit_parsed_filing, cached=True)
    cached_block = render_question_block(
        question, offset=1, parsed_by_doc={"UNIT_2023_10K": cached}, verdicts=verdicts
    )
    fresh_block = render_question_block(
        question, offset=1, parsed_by_doc={"UNIT_2023_10K": unit_parsed_filing}, verdicts=verdicts
    )

    assert "parsed document: cache hit (parsed at most once across runs)" in cached_block
    assert "parsed document: parsed fresh this run" in fresh_block


def test_question_block_clips_long_page_texts():
    """The clip applies to serialized parsed-page text from the canned cache entry."""
    from docling_core.types.doc import DocItemLabel, DoclingDocument, PageItem, Size

    from rag_core import parsing
    from rag_core.page_offset import MAX_QUOTED_CHARS, question_matches, render_question_block
    from tests.unit_filing import provenance

    long_text = "word " * 600  # ~3000 chars, well past the clip
    document = DoclingDocument(name="UNIT_2023_10K")
    document.pages[1] = PageItem(page_no=1, size=Size(width=100.0, height=100.0))
    document.add_text(label=DocItemLabel.PARAGRAPH, text=long_text, prov=provenance(1))
    from rag_core.parsing import ParsedFiling

    canned_entry = ParsedFiling(
        doc_name="UNIT_2023_10K", document=document, pages=parsing.page_infos(document)
    )
    question = unit_question_on_gold_page(0, text=long_text[:200])
    verdicts = question_matches(question, offset=1, page_texts={1: long_text})

    block = render_question_block(
        question, offset=1, parsed_by_doc={"UNIT_2023_10K": canned_entry}, verdicts=verdicts
    )

    assert f"[+{len(long_text) - MAX_QUOTED_CHARS} chars truncated]" in block


def test_match_in_pages_falls_back_to_line_coverage_when_containment_fails():
    """Cover pages and tables serialize in different order than the gold rendering:
    direct containment fails, but per-line coverage of the evidence still decides.
    """
    from rag_core.page_offset import match_in_pages

    # gold evidence, line-shuffled in the page: containment fails, coverage does not
    evidence = "Line one\nCash and cash equivalents\nLine three"
    page_n = "Cash and cash equivalents\nprose\nLine three\nheader\nLine one"

    assert match_in_pages(evidence, "", "", "") == "none"  # empty pages: no coverage
    assert match_in_pages(evidence, "", page_n, "") == "N"
    assert match_in_pages(evidence, "", "prose", page_n) == "N+1"


def test_line_coverage_threshold_is_eighty_percent_of_the_evidence_lines():
    from rag_core.page_offset import LINE_COVERAGE_THRESHOLD, match_in_pages

    assert LINE_COVERAGE_THRESHOLD == 0.8
    # 2 of 3 lines (~0.67) in page N, the third only on N+1: no single-page match
    evidence = "alpha line\nbeta line\ngamma line"
    below = "alpha line\nbeta line"
    above = "alpha line\nbeta line\ngamma line\nextra prose"
    at_threshold = "intro\nalpha line\nbeta line\ngamma line"  # exactly 0.8 (4/5)

    assert match_in_pages(evidence, "", below, "") == "none"
    assert match_in_pages(evidence, "", "", above) == "N+1"
    assert match_in_pages(evidence, "", at_threshold, "") == "N"


def test_line_coverage_reads_the_full_page_evidence_text_as_well():
    from rag_core.page_offset import match_in_pages

    # the excerpt lines alone stay under the threshold; the full-page rendering's
    # lines cross it — the fallback reads BOTH evidence texts
    evidence_excerpt = "single distinctive line"
    evidence_full = "alpha line\nbeta line\ngamma line\ndelta line"
    page_n = "alpha line\nbeta line\ngamma line\ndelta line"

    assert (
        match_in_pages(evidence_excerpt, evidence_full, page_n, "") == "N"
    )
    assert match_in_pages(evidence_excerpt, evidence_full, "", "") == "none"
