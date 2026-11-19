"""Prompt contracts as pure functions: assembly, mechanical citation mapping, sufficiency.

The prompt builder is observed directly — no LLM, no retriever, no network
(prompt building is a pure seam per the spec's Testing Decisions).
"""

import pytest

from rag_core import eval as eval_module
from rag_core import prompts
from rag_core.interfaces import Chunk


def chunk(rank: int, doc_name: str = "AMD_2022_10K", page: int = 12) -> Chunk:
    """A canned Chunk whose text names its rank, so order mistakes are visible."""
    return Chunk(
        doc_id=f"doc-{doc_name}",
        doc_name=doc_name,
        page=page,
        section_path=["Item 7", "MD&A"],
        chunk_hash=f"hash-{rank}",
        text=f"Source text number {rank} speaks of quick ratios and units.",
    )


CHUNKS = [chunk(1), chunk(2, doc_name="AMCOR_2023_10K", page=7), chunk(3, page=99)]


class TestSourceNumbering:
    def test_numbered_sources_rank_positionally_from_one(self):
        block = prompts.numbered_sources(CHUNKS)

        assert "[1]" in block and "[2]" in block and "[3]" in block
        assert block.index("[1]") < block.index("[2]") < block.index("[3]")
        # rank n carries the SAME text that rank n had in the chunk list — the
        # [n] citation contract lives precisely on this correspondence
        for rank, marker_text in [(1, "Source text number 1"), (2, "Source text number 2")]:
            tail = block[block.index(f"[{rank}]") :]
            assert marker_text in tail and marker_text not in block[: block.index(f"[{rank}]")]

    def test_each_source_line_carries_doc_name_and_served_page(self):
        block = prompts.numbered_sources([chunk(1, doc_name="AMCOR_2023_10K", page=7)])

        assert "AMCOR_2023_10K" in block
        assert "served page 7" in block  # the served page (1-indexed) is on the line

    def test_empty_source_list_makes_an_empty_block(self):
        assert prompts.numbered_sources([]) == ""


class TestPromptAssembly:
    QUESTION = "What is AMCOR's FY2023 quick ratio?"

    def test_prompt_carries_the_question_and_the_numbered_sources(self):
        text = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert self.QUESTION in text
        for rank in (1, 2, 3):
            assert f"[{rank}]" in text

    def test_prompt_demands_sources_only(self):
        text = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert "ONLY the numbered sources" in text

    def test_prompt_demands_n_citations(self):
        text = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert "Cite each claim with the [n] number" in text

    def test_prompt_demands_units_and_a_brief_calculation_for_numeric_answers(self):
        text = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert "units" in text
        assert "calculation" in text

    def test_prompt_carries_the_exact_insufficiency_escape(self):
        text = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert prompts.INSUFFICIENCY_STATEMENT in text
        assert "EXACTLY" in text

    def test_prompt_demands_english(self):
        text = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert "in English" in text

    def test_prompt_with_zero_sources_is_still_contract_complete(self):
        text = prompts.build_prompt(self.QUESTION, [])

        assert self.QUESTION in text
        assert prompts.INSUFFICIENCY_STATEMENT in text

    def test_build_prompt_is_pure_text_in_text_out(self):
        """No LLM/network object involved: chunks + question in, str out."""
        result = prompts.build_prompt(self.QUESTION, CHUNKS)

        assert isinstance(result, str)


class TestCitationMechanics:
    def test_markers_map_to_their_rank_across_the_whole_chunk_list(self):
        marks = prompts.citations(
            "FY2023 quick ratio is 0.69 [1]; FY2022 was 0.67 [2]. Both from sources.",
            CHUNKS,
        )

        assert marks == [
            {"n": 1, "doc_name": "AMD_2022_10K", "page": 12, "chunk_hash": "hash-1"},
            {"n": 2, "doc_name": "AMCOR_2023_10K", "page": 7, "chunk_hash": "hash-2"},
        ]

    def test_marker_ranks_back_to_chunk_fields_not_guesses(self):
        # [3] must resolve to the THIRD chunk's identity, mechanically
        (mark,) = prompts.citations("A seen at page 99. [3]", CHUNKS)

        assert mark["page"] == 99 and mark["doc_name"] == "AMD_2022_10K"

    def test_first_appearance_order_with_duplicates_deduplicated(self):
        marks = prompts.citations("[2] said, then [1], and [2] again", CHUNKS)

        assert [mark["n"] for mark in marks] == [2, 1]

    def test_markers_past_the_source_list_are_dropped_never_guessed(self):
        marks = prompts.citations("Suspiciously specific: [5]", CHUNKS)

        assert marks == []  # no source 5 was numbered; nothing may be fabricated

    def test_zero_citation_answer_maps_to_nothing(self):
        assert prompts.citations("No markers at all.", CHUNKS) == []

    def test_the_marker_pattern_has_one_owner_in_the_prompts_module(self):
        """ONE compiled regex serves citation mapping here and marker stripping
        in the deterministic scorer; the scorer imports it, never re-exports a
        twin (CODING_STANDARDS.md, "One owner per shape")."""
        assert prompts.CITATION_MARKERS.findall("0.69 [1], up from 0.67 [2]") == ["1", "2"]
        assert not hasattr(eval_module, "CITATION_MARKERS")

    def test_the_extraction_survives_numbers_elsewhere_in_the_text(self):
        """Real text carries numbers (pages, years) — bracketed counts only are markers."""
        marks = prompts.citations(
            "In FY2023, reported on page 12, the ratio [1] differs from 2022 [2] not [12]",
            CHUNKS,
        )

        assert [mark["n"] for mark in marks] == [1, 2]  # [12] is past the list of 3


class TestInsufficiencyDetection:
    def test_the_exact_statement_is_detected(self):
        assert prompts.is_insufficient(prompts.INSUFFICIENCY_STATEMENT)

    def test_statement_with_around_text_is_detected(self):
        text = f"Sadly, {prompts.INSUFFICIENCY_STATEMENT.lower()} — nothing else to say."

        assert prompts.is_insufficient(text)

    def test_a_normal_sourced_answer_is_not_flagged(self):
        assert not prompts.is_insufficient("The quick ratio is 0.69 [1].")

    def test_sufficiency_polarity_never_conflates(self):
        assert not prompts.is_insufficient("Sources contain sufficient information.")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
