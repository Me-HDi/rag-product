"""Point identity, payload contract, and the single enrichment point for chunking.

No network, no PDFs: chunks are built from an in-memory DoclingDocument fixture (see
tests/unit_filing.py). The real-tokenizer path is a separate, cache-gated smoketest
(it skips without a local HF cache) — see its own test in tests/test_tokenizer.py.
"""

import uuid
from pathlib import Path

from rag_core.chunking import assemble_chunk_text, build_chunks, chunk_hash, doc_id, point_id
from rag_core.parsing import ParsedFiling
from tests.unit_filing import (
    PAGE_TEXT,
    SECTION_PATHS,
    UNIT_DOC_NAME,
    WordTokenizer,
    unit_chunk,
)

# An independent source of truth for uuid5 composition: the stdlib's own definition.
DOC_ID_NAMESPACE = uuid.UUID("7567881f-c688-4298-ac68-6e2729bd4217")


def payload_text(page: int) -> str:
    """The fixture's expected payload text for one page: header line, blank line, body."""
    return f"{UNIT_DOC_NAME} > {SECTION_PATHS[page][0]}\n\n{PAGE_TEXT[page]}"


def test_doc_id_is_a_stable_uuid5_of_the_doc_name():
    """doc_id: uuid5 of the doc_name under the documented namespace — not the name text."""
    first = doc_id("AMD_2022_10K")
    second = doc_id("AMD_2022_10K")

    assert first == second == str(uuid.uuid5(DOC_ID_NAMESPACE, "AMD_2022_10K"))
    assert first != "AMD_2022_10K"  # the identifier is never the doc_name text


def test_doc_id_differs_across_filings_and_across_case_variants():
    assert doc_id("AMD_2022_10K") != doc_id("3M_2023Q2_10Q")
    assert doc_id("AMD_2022_10K") != doc_id("amd_2022_10k")  # doc_names are exact strings


def test_chunk_hash_is_content_identity_of_doc_name_section_path_and_text():
    section_path = ["Item 7", "Management's Discussion"]

    first = chunk_hash("AMD_2022_10K", section_path, "Net sales were $23,601 million.")
    second = chunk_hash("AMD_2022_10K", section_path, "Net sales were $23,601 million.")

    assert first == second
    assert len(first) == 64  # sha256 hex digest
    assert int(first, 16) >= 0


def test_chunk_hash_changes_when_any_content_identity_field_changes():
    base = chunk_hash("AMD_2022_10K", ["Item 7"], "text")

    assert chunk_hash("3M_2023Q2_10Q", ["Item 7"], "text") != base
    assert chunk_hash("AMD_2022_10K", ["Item 8"], "text") != base
    assert chunk_hash("AMD_2022_10K", ["Item 7"], "text2") != base


def test_point_id_is_uuid5_over_doc_id_and_chunk_hash_and_is_stable():
    doc = doc_id("AMD_2022_10K")
    sha = chunk_hash("AMD_2022_10K", ["Item 7"], "text")

    first = point_id(doc, sha)
    second = point_id(doc, sha)

    assert first == second
    assert first == str(uuid.uuid5(uuid.UUID(doc), sha))
    assert first != point_id(doc, chunk_hash("AMD_2022_10K", ["Item 7"], "other text"))
    assert first != point_id(doc_id("3M_2023Q2_10Q"), sha)  # point ids never cross filings


# --- build_chunks: the six-field payload contract on the in-memory Filing -------------


def test_build_chunks_produces_one_chunk_per_known_text_item(unit_parsed_filing):
    chunks = build_chunks(unit_parsed_filing, embedding_tokenizer=WordTokenizer())

    assert [chunk.text for chunk in chunks] == [payload_text(page) for page in PAGE_TEXT]


def test_every_chunk_carries_the_full_six_field_payload_contract(unit_parsed_filing):
    chunks = build_chunks(unit_parsed_filing, embedding_tokenizer=WordTokenizer())

    for chunk in chunks:
        assert chunk.doc_name == UNIT_DOC_NAME  # doc_name
        assert chunk.doc_id == doc_id(UNIT_DOC_NAME)  # doc_id
        assert chunk.section_path in SECTION_PATHS.values()  # section_path, list[str]
        assert chunk.text == payload_text(chunk.page)  # text: header + the chunker's text
        assert chunk.chunk_hash == chunk_hash(  # chunk_hash: over the payload identity
            UNIT_DOC_NAME, chunk.section_path, chunk.text
        )
        assert chunk.score is None  # retrieval may attach a score later; not part of the contract


def test_served_page_comes_from_provenance_and_is_one_indexed(unit_parsed_filing):
    chunks = build_chunks(unit_parsed_filing, embedding_tokenizer=WordTokenizer())

    by_section = {chunk.section_path[0]: chunk.page for chunk in chunks}
    # Responds to the document's own numbering: the balance-sheet text sits on page 1,
    # the income-statement text on page 2 — not 2 and 3, i.e. genuinely 1-indexed.
    assert by_section == {"Balance Sheet": 1, "Income Statement": 2}
    assert all(1 <= chunk.page <= 2 for chunk in chunks)


def test_section_path_comes_from_the_provenance_headings_path(unit_parsed_filing):
    chunks = build_chunks(unit_parsed_filing, embedding_tokenizer=WordTokenizer())

    assert all(isinstance(chunk.section_path, list) for chunk in chunks)
    assert sorted(chunk.section_path for chunk in chunks) == [
        ["Balance Sheet"],
        ["Income Statement"],
    ]  # headings path, ordered by heading level


# --- the single enrichment point ------------------------------------------------------


def test_rechunking_the_same_filing_yields_identical_ids_and_text(unit_parsed_filing, tmp_path):
    """Two chunk paths — a live chunking pass and a cache-roundtrip pass — agree in ids.

    The second path serializes the document (exactly what the parse cache stores) and
    re-loads it before chunking again: same text, same section paths, same chunk
    hashes, same point ids — uuid5 stability, idempotent re-ingest before any store.
    """

    def fingerprint(chunks):
        return [
            (
                point_id(chunk.doc_id, chunk.chunk_hash),
                chunk.chunk_hash,
                chunk.section_path,
                chunk.page,
                chunk.text,
            )
            for chunk in chunks
        ]

    direct = fingerprint(build_chunks(unit_parsed_filing, embedding_tokenizer=WordTokenizer()))

    cached_file = tmp_path / "doc.json"
    unit_parsed_filing.document.save_as_json(cached_file)  # exactly the cache's payload
    reloaded = type(unit_parsed_filing.document).load_from_json(cached_file)
    reparse = ParsedFiling(
        doc_name=unit_parsed_filing.doc_name, document=reloaded, pages=unit_parsed_filing.pages
    )
    second_path = fingerprint(build_chunks(reparse, embedding_tokenizer=WordTokenizer()))

    assert second_path == direct


def test_assemble_chunk_text_is_deterministic_across_two_chunk_paths():
    """The same underlying chunk content always assembles to the same payload text."""
    chunker_path = unit_chunk(PAGE_TEXT[1], ["Balance Sheet"])  # born from a chunker
    payload_path = unit_chunk(PAGE_TEXT[1], ["Balance Sheet"])  # the same chunk, rebuilt

    first = assemble_chunk_text(
        chunker_path.text, doc_name=UNIT_DOC_NAME, section_path=["Balance Sheet"]
    )
    second = assemble_chunk_text(
        payload_path.text, doc_name=UNIT_DOC_NAME, section_path=["Balance Sheet"]
    )

    assert first == second == payload_text(1)
    assert (
        assemble_chunk_text(PAGE_TEXT[1], doc_name=UNIT_DOC_NAME, section_path=["Balance Sheet"])
        == first
    )


def test_assemble_chunk_text_without_header_parts_returns_the_text_verbatim():
    """No doc_name and no headings: nothing to ground, the chunker's text stands alone."""
    assert assemble_chunk_text("body text") == "body text"


def test_build_chunks_text_is_exactly_the_single_builders_output(unit_parsed_filing):
    """Payload text == assemble_chunk_text of the underlying docling chunk, per item."""
    from docling.chunking import HybridChunker

    chunks = build_chunks(unit_parsed_filing, embedding_tokenizer=WordTokenizer())
    underlying = list(
        HybridChunker(tokenizer=WordTokenizer()).chunk(unit_parsed_filing.document)
    )

    assert [chunk.text for chunk in chunks] == [
        assemble_chunk_text(
            docling_chunk.text,
            doc_name=unit_parsed_filing.doc_name,
            section_path=docling_chunk.meta.headings or [],
        )
        for docling_chunk in underlying
    ]


def test_no_second_chunk_text_assembly_site_exists_in_the_package():
    """Structural guard: assemble_chunk_text stays the package's only chunk-text writer."""
    rag_core_src = Path(__file__).resolve().parents[1] / "src" / "rag_core"
    sources = {path: path.read_text(encoding="utf-8") for path in rag_core_src.glob("*.py")}

    mentions = {
        path.name for path, source in sources.items() if "assemble_chunk_text" in source
    }
    assert mentions == {"chunking.py"}  # no grep-able second site anywhere in the package

    definitions = [
        line for line in sources[rag_core_src / "chunking.py"].splitlines()
        if line.startswith("def assemble_chunk_text")
    ]
    assert len(definitions) == 1  # honest single site: one definition, called by build_chunks
