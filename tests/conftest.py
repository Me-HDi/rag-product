"""Test fixtures shared across the suite: the in-memory Filing behind the contracts."""

import pytest

from tests.unit_filing import unit_document as _unit_document


@pytest.fixture()
def unit_parsed_filing():
    """The fixture Filing, parsed-without-PDF: ParsedFiling with per-page provenance."""
    from rag_core.parsing import ParsedFiling, page_infos

    document = _unit_document()
    return ParsedFiling(
        doc_name=document.name,
        document=document,
        pages=page_infos(document),
    )
