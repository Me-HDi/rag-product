"""Shared in-memory Filing facts and fixtures: known pages, sections, and provenance.

Everything here is offline: DoclingDocument objects constructed by hand so chunk and
page contracts are testable without a PDF, a parse, or the HF hub. Single source of
truth imported by conftest and the test modules alike (`tests` is a namespace package).
"""

from docling.chunking import DocChunk
from docling_core.transforms.chunker.hierarchical_chunker import DocMeta
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    PageItem,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.base import CoordOrigin

UNIT_DOC_NAME = "UNIT_2023_10K"

# The fixture's ground truth, stated once: per served page its text and section path.
PAGE_TEXT = {
    1: "Cash and cash equivalents were 689 million dollars.",
    2: "Net sales were 34000 million dollars.",
}
SECTION_PATHS = {1: ["Balance Sheet"], 2: ["Income Statement"]}
PAGE_COUNT = len(PAGE_TEXT)


class WordTokenizer(BaseTokenizer):
    """A tokenizer stand-in: one token per whitespace word, 512-token budget."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def get_max_tokens(self) -> int:
        return 512

    def get_tokenizer(self) -> None:
        return None


def provenance(page_no: int) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page_no,
        bbox=BoundingBox.from_tuple((0.0, 0.0, 10.0, 10.0), origin=CoordOrigin.TOPLEFT),
        charspan=(0, 10),
    )


def unit_document() -> DoclingDocument:
    """A 2-page Filing: page 1 under 'Balance Sheet', page 2 under 'Income Statement'."""
    doc = DoclingDocument(name=UNIT_DOC_NAME)
    for page_no in PAGE_TEXT:
        doc.pages[page_no] = PageItem(page_no=page_no, size=Size(width=100.0, height=100.0))
    for page_no, text in PAGE_TEXT.items():
        heading = doc.add_heading(SECTION_PATHS[page_no][0], level=1, prov=provenance(page_no))
        doc.add_text(
            label=DocItemLabel.PARAGRAPH,
            text=text,
            parent=heading,
            prov=provenance(page_no),
        )
    return doc


def unit_chunk(text: str, headings: list[str], page_no: int = 1) -> DocChunk:
    """A canned DocChunk as the docling chunker would emit it for one text item."""
    item = DoclingDocument(name=UNIT_DOC_NAME).add_text(
        label=DocItemLabel.PARAGRAPH, text=text, prov=provenance(page_no)
    )
    return DocChunk(text=text, meta=DocMeta(doc_items=[item], headings=headings))
