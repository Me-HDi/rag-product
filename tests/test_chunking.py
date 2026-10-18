"""Point identity and payload contract for Chunk building (pure-function seams).

No network, no PDFs: chunks are built from an in-memory DoclingDocument fixture. The
real-tokenizer path is a separate, cache-gated smoketest (pytest tunneled to skip
offline) — see `test_build_chunks_smoketests_the_real_embedding_tokenizer`.
"""

import uuid

from rag_core.chunking import chunk_hash, doc_id, point_id

# An independent source of truth for uuid5 composition: the stdlib's own definition.
DOC_ID_NAMESPACE = uuid.UUID("7567881f-c688-4298-ac68-6e2729bd4217")


def test_doc_id_is_geometry_stable_uuid5_of_doc_name():
    """doc_id: uuid5 of the doc_name under the documented namespace — not the name text."""
    first = doc_id("AMD_2022_10K.pdf")
    second = doc_id("AMD_2022_10K.pdf")

    assert first == second == str(uuid.uuid5(DOC_ID_NAMESPACE, "AMD_2022_10K.pdf"))
    assert first != "AMD_2022_10K.pdf"  # the identifier is never the doc_name text
    assert uuid.UUID(first) == uuid.uuid5(DOC_ID_NAMESPACE, "AMD_2022_10K.pdf")


def test_doc_id_differs_for_different_filings_but_not_for_their_names_case():
    assert doc_id("AMD_2022_10K.pdf") != doc_id("3M_2023Q2_10Q")
    assert doc_id("AMD_2022_10K.pdf") != doc_id("amd_2022_10k.pdf")


def test_chunk_hash_is_content_identity_of_doc_name_section_path_and_text():
    section_path = ["Item 7", "Management's Discussion"]

    first = chunk_hash("AMD_2022_10K.pdf", section_path, "Net sales were $23,601 million.")
    second = chunk_hash("AMD_2022_10K.pdf", section_path, "Net sales were $23,601 million.")

    assert first == second
    assert len(first) == 64  # sha256 hex digest
    assert int(first, 16) >= 0


def test_chunk_hash_changes_when_any_content_identity_field_changes():
    base = chunk_hash("AMD_2022_10K.pdf", ["Item 7"], "text")

    assert chunk_hash("3M_2023Q2_10Q", ["Item 7"], "text") != base
    assert chunk_hash("AMD_2022_10K.pdf", ["Item 8"], "text") != base
    assert chunk_hash("AMD_2022_10K.pdf", ["Item 7"], "text2") != base


def test_point_id_is_uuid5_over_doc_id_and_chunk_hash_and_is_stable():
    doc = doc_id("AMD_2022_10K.pdf")
    sha = chunk_hash("AMD_2022_10K.pdf", ["Item 7"], "text")

    first = point_id(doc, sha)
    second = point_id(doc, sha)

    assert first == second
    assert first == str(uuid.uuid5(uuid.UUID(doc), sha))
    assert first != point_id(doc, chunk_hash("AMD_2022_10K.pdf", ["Item 7"], "other text"))
    assert first != point_id(doc_id("3M_2023Q2_10Q"), sha)  # point ids never cross filings
