"""Filing PDF fetching and Docling parsing with a disk parse cache.

Fetch: extends the ticket-02 seam (`rag_core.data.fetch_missing`) semantics — only files
missing on disk are downloaded, into `data/pdfs/<doc_name>.pdf`, keyed exactly by
doc_name (verified 1:1 doc_name ↔ `<doc_name>.pdf`, no normalization layer). The
doc_links come from the upstream `financebench_document_information.jsonl` already in
`data/`. The docling parse stage never runs against the network; downloads are the
only live step and never re-fetch present PDFs.

Parse: `parse_filing` parses a Filing PDF with Docling and caches the parsed document
serialization on disk under `data/parse_cache/`, keyed by filing identity — doc_name +
sha256 of the PDF bytes + docling version — so re-chunking never re-parses: a cache hit
loads the stored DoclingDocument and emits the `parse` stage log with `cached: true`.

Pages: the served page (1-indexed, what chunks carry and citations show) is produced
from Docling provenance in exactly one place: `served_page`. Docling's own page
numbers are 1-indexed already (docling-core ProvenanceItem.page_no); the benchmark's
gold pages are the 0-indexed world and their conversion happens through the additive
`gold_page_offset` in the eval seam, never here — this pipeline only ever emits
1-indexed served pages, and `served_page` pins that semantic.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from docling_core.types.doc import DoclingDocument

from rag_core import data
from rag_core.logging_setup import log_stage

DATA_DIR = data.DATA_DIR
DOC_INFO_FILE = data.DOC_INFO_FILE  # upstream per-filing metadata; doc_link into it
PDFS_DIR = DATA_DIR / "pdfs"
PARSE_CACHE_DIR = DATA_DIR / "parse_cache"
CACHE_VERSION = 1

# Substitute doc links, verified page-identical to the benchmark's own renderings (gold
# evidence text sits on the same PDF page). The upstream doc_links below went dead:
# pepsico.gcs-web.com answers 403 even to a browser User-Agent and
# johnsonandjohnson.gcs-web.com stopped resolving at all, so the corpus would be three
# Filings short forever. The fetcher tries the upstream doc_link first, then these.
FALLBACK_DOC_LINKS: Mapping[str, str] = {
    "PEPSICO_2022_10K": "https://investors.pepsico.com/docs/pepsico-5v9wci20/"
    "media/Files/investors/q4-2022-form-10k.pdf",
    "JOHNSON_JOHNSON_2022_10K": "https://d18rn0p25nwr6d.cloudfront.net/CIK-0000200406/"
    "2d8bead4-a89a-4802-8c63-1266ad78e6a2.pdf",
    "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30": "https://d18rn0p25nwr6d.cloudfront.net/"
    "CIK-0000200406/387dd5a0-e4c2-4e11-8dfa-179c16a79c2f.pdf",
}

# The one spot maps a Docling provenance page number to the served page (1-indexed).
ServedPage = int

Fetch = data.Fetch  # same seam shape as ticket 02: fetch(target_path, url)

# Plain requests go out under the project UA; mirrors that answer 403 to plain bots
# (investor-relations CDNs are known to) get one browser-like User-Agent onward.
_USER_AGENT = "rag-product-fetcher/0.1 (+filing-pdf fetch)"
_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)
_RETRY_BACKOFF_SECONDS = (1.5, 4.5, 10.0)


@dataclass(frozen=True, slots=True)
class FetchReport:
    """What a PDF-fetch pass did: fetched now, already present, lacking a doc_link, failing."""

    doc_names: list[str]
    fetched: list[str]
    already_present: list[str]
    missing_doc_link: list[str]
    errors: list[dict] = (  # per-Filing: the doc that could not be fetched at all
        field(default_factory=list)
    )


@dataclass(frozen=True, slots=True)
class ServedPageInfo:
    """Per-page provenance of the parsed Filing: its own numbering, 1-indexed."""

    page: ServedPage
    width: float
    height: float


@dataclass(frozen=True)
class ParsedFiling:
    """A parsed Filing: DoclingDocument plus its per-page provenance.

    `document` is the DoclingDocument (chunking input, shared with the parse cache);
    `pages` carries the document's own page count and per-page identifiers as served
    pages; `pdf_sha256` and `docling_version` are the identity that numbered the
    parse-cache entry it came through (or None when parsed outside the cache path).
    """

    doc_name: str
    document: DoclingDocument
    pages: tuple[ServedPageInfo, ...]
    pdf_sha256: str | None = None
    docling_version: str | None = None
    cached: bool = False

    @property
    def page_count(self) -> int:
        return len(self.pages)


def pdf_path(doc_name: str, *, data_dir: Path = DATA_DIR) -> Path:
    """The on-disk PDF path of a Filing: `<data_dir>/pdfs/<doc_name>.pdf`."""
    return Path(data_dir) / "pdfs" / f"{doc_name}.pdf"


def _cpu_threads() -> int:
    """All logical cores (1 when the count is unavailable): the thread-count default.

    Parsing is CPU-bound pure compute (layout model + TableFormer over page images),
    nothing else runs on this box during a parse, so every logical core works; the
    OS scheduler still shares them with anything that shows up mid-run.
    """
    return os.cpu_count() or 1


@dataclass(frozen=True)
class ParsingKnobs:
    """Local Docling pipeline settings, config-driven — non-provider knobs in config too.

    `ocr=False`: SEC filings are born-digital PDFs — the embedded text layer is exact,
    OCR only burns CPU per page to reproduce it (the with-OCR baseline measured
    ~3.7 s/page; the OCR-off expectation is closer to 1 s/page or better).
    `table_mode="accurate"`: tables carry the benchmark's gold numbers, so TableFormer
    runs in its most accurate mode — table-structure extraction itself stays on
    regardless of `ocr`, `table_mode` tunes its accuracy/speed instead.
    `num_threads` defaults to every logical core (see `_cpu_threads`).
    """

    ocr: bool = False
    table_mode: str = "accurate"
    num_threads: int = field(default_factory=_cpu_threads)

    @classmethod
    def from_config(cls, block: Mapping[str, Any] | None) -> "ParsingKnobs":
        """The knobs a config `parsing:` block asks for; absent/falsey keys → defaults.

        Falsey never disables: `ocr: false` equals the default anyway, while
        `num_threads: 0` or `table_mode: ""` cannot mean "no threads"/"no mode" —
        such keys fall back to the base default instead of zeroing anything out.
        """
        base = cls()
        if block is None:
            return base
        return cls(
            ocr=bool(block.get("ocr") or base.ocr),
            table_mode=str(block.get("table_mode") or base.table_mode),
            num_threads=int(block.get("num_threads") or base.num_threads),
        )


def build_pipeline_options(knobs: ParsingKnobs) -> Any:
    """The Docling `PdfPipelineOptions` a parse runs under, mapped purely from knobs.

    Kept a plain function so the knobs → pipeline wiring is testable without
    launching Docling's layout models.
    """
    from docling.datamodel.pipeline_options import (
        AcceleratorDevice,
        AcceleratorOptions,
        PdfPipelineOptions,
        TableFormerMode,
    )

    options = PdfPipelineOptions()
    options.do_ocr = knobs.ocr
    # Table structure stays on independently of OCR: the benchmark's gold numbers sit
    # in tables, and `table_mode` tunes that extractor's accuracy (TableFormer
    # ACCURATE/FAST), it does not toggle the extractor off.
    options.do_table_structure = True
    options.table_structure_options.mode = TableFormerMode[knobs.table_mode.upper()]
    options.accelerator_options = AcceleratorOptions(
        num_threads=knobs.num_threads, device=AcceleratorDevice.CPU
    )
    return options


def load_doc_links(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """doc_name → per-Filing doc_link (investor-relations PDF URL) from upstream data."""
    rows = data.load_jsonl(Path(data_dir) / DOC_INFO_FILE)
    return {
        row["doc_name"]: str(row["doc_link"])
        for row in rows
        if row.get("doc_link")
    }


def fetch_pdfs(
    doc_names: Iterable[str],
    *,
    data_dir: Path = DATA_DIR,
    fetch: Fetch | None = None,
) -> FetchReport:
    """Fetch the Filing PDFs missing under `<data_dir>/pdfs/`; report what happened.

    Idempotent like `rag_core.data.fetch_missing`: only missing files are downloaded,
    via the same fetch seam. Filings without a doc_link row are reported and skipped
    rather than guessed at; a fetch that fails at every source (upstream doc_link
    first, then the verified fallback, if any) is reported in `errors` so one flaky
    mirror cannot end the run.
    """
    fetcher = stubborn_http_fetch if fetch is None else fetch
    doc_names = list(doc_names)
    doc_links = load_doc_links(data_dir)

    fetched: list[str] = []
    already_present: list[str] = []
    missing_doc_link: list[str] = []
    errors: list[dict] = []
    for doc_name in doc_names:
        target = pdf_path(doc_name, data_dir=data_dir)
        if target.is_file():
            already_present.append(doc_name)
            continue
        sources = []
        if doc_name in doc_links:
            sources.append(doc_links[doc_name])
        if doc_name in FALLBACK_DOC_LINKS:
            sources.append(FALLBACK_DOC_LINKS[doc_name])
        if not sources:
            missing_doc_link.append(doc_name)
            continue
        source_error: BaseException | None = None
        for source in sources:  # upstream doc_link first, verified fallback second
            try:
                fetcher(target, source)
            except Exception as error:  # one dead mirror is a report, not a stop
                source_error = error
                continue
            source_error = None
            fetched.append(doc_name)
            break
        if source_error is not None:
            errors.append({"doc_name": doc_name, "error": _describe(source_error)})
    return FetchReport(
        doc_names=doc_names,
        fetched=fetched,
        already_present=already_present,
        missing_doc_link=missing_doc_link,
        errors=errors,
    )


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def stubborn_http_fetch(
    target: Path,
    url: str,
    *,
    attempts: int = len(_RETRY_BACKOFF_SECONDS) + 1,
    sleep: Callable[[float], None] = time.sleep,
    fetch: Fetch | None = None,
) -> None:
    """Fetch with retry and a browser-like User-Agent fallback; mirrors are flaky.

    Every failure retries after a short backoff; a plain request answered 403 retries
    with a browser-like User-Agent (developer-facing UA into public mirrors). Any
    answer other than 403/5xx/network failure is permanent and raises immediately.
    The last failure, if the attempts run out, is raised.
    """
    http_fetch = data.http_fetch if fetch is None else fetch
    user_agent = _USER_AGENT
    for attempt, backoff in enumerate(_RETRY_BACKOFF_SECONDS[: attempts - 1], start=1):
        try:
            http_fetch(target, url, headers={"User-Agent": user_agent})
            return
        except urllib.error.HTTPError as error:
            if error.code in range(400, 500) and error.code != 403:
                raise  # permanent client error: no retry helps
            if error.code == 403:
                user_agent = _BROWSER_USER_AGENT
        except urllib.error.URLError:
            pass
        sleep(backoff)
    http_fetch(target, url, headers={"User-Agent": user_agent})  # last attempt raises if failed


def file_sha256(path: Path) -> str:
    """Full sha256 hex digest of a file's bytes — the PDF half of the filing identity."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def docling_version() -> str:
    """The installed docling package version — part of the filing identity."""
    return importlib.metadata.version("docling")


def parse_cache_key(doc_name: str, pdf_sha256: str, *, docling_version: str) -> str:
    """Filing identity behind a parse-cache entry: doc_name + pdf sha256 + docling version."""
    return f"{doc_name}-{pdf_sha256[:16]}-docling-{docling_version}"


def served_page(provenance_page_no: int) -> ServedPage:
    """THE spot mapping Docling page provenance to the served page (1-indexed).

    Docling provenance pages are 1-indexed (docling-core `ProvenanceItem.page_no`), so
    the served page is the provenance number itself; benchmark gold pages are
    0-indexed and turn into served pages only through the additive
    `gold_page_offset` in the eval seam — never here. Every chunk page emitted by
    this package flows through this call, keeping serving pages consistent.
    """
    return provenance_page_no


def page_infos(document: DoclingDocument) -> tuple[ServedPageInfo, ...]:
    """Per-page provenance of a parsed document, ordered 1..page_count."""
    pages = sorted(document.pages.items())
    return tuple(
        ServedPageInfo(page=served_page(page_no), width=page.size.width, height=page.size.height)
        for page_no, page in pages
    )


def page_text(parsed_filing: ParsedFiling, page: ServedPage) -> str:
    """The parsed text of one served page: serialized items laid out on it, in doc order.

    Table content is page text too: the benchmark's gold evidence passages sit
    inside tables (financial statements), and TableFormer's cells are the parse of
    that content — each table on the page contributes its cells (doc order), so
    evidence matching sees the numbers.
    """
    texts = []
    for item in parsed_filing.document.texts:
        item_pages = {served_page(prov.page_no) for prov in item.prov}
        if page in item_pages and getattr(item, "text", None):
            texts.append(item.text)
    for table in parsed_filing.document.tables:
        table_pages = {served_page(prov.page_no) for prov in table.prov}
        if page in table_pages:
            texts.append(
                "\n".join(
                    cell.text
                    for cell in table.data.table_cells
                    if getattr(cell, "text", None)
                )
            )
    return "\n".join(texts)


def parse_filing(
    doc_name: str,
    *,
    data_dir: Path = DATA_DIR,
    cache_dir: Path = PARSE_CACHE_DIR,
    parsing_config: Mapping[str, Any] | None = None,
    parse: Callable[[Path], DoclingDocument] | None = None,
) -> ParsedFiling:
    """Parse one Filing PDF through the parse cache; a cache hit re-parses nothing.

    The parsed document serialization is cached on disk under `cache_dir` keyed by
    `parse_cache_key(doc_name, pdf_sha256, docling_version)` — a later run with the
    same Filing (same PDF bytes, same docling) loads the cached document instead of
    parsing, and the `parse` stage log says so with `cached: true` (the acceptance
    hook for "parse happens at most once across runs").

    `parsing_config` carries the local pipeline knobs (`ParsingKnobs.from_config`);
    fresh parses run under them, cache hits don't re-run the pipeline at all.
    """
    pdf = pdf_path(doc_name, data_dir=data_dir)
    if not pdf.is_file():
        raise FileNotFoundError(
            f"missing Filing PDF for {doc_name!r}: {pdf} — run the fetch step first"
        )
    knobs = ParsingKnobs.from_config(parsing_config)
    key = parse_cache_key(doc_name, file_sha256(pdf), docling_version=docling_version())
    cache_file = Path(cache_dir) / f"{key}.json"

    started = time.perf_counter()
    if cache_file.is_file():
        document = DoclingDocument.load_from_json(cache_file)
        cached = True
        pdf_sha256: str | None = None
        docling_version_used: str | None = None
    else:
        parser = parse if parse is not None else partial(_docling_pdf_parse, knobs=knobs)
        document = parser(pdf)
        pdf_sha256 = file_sha256(pdf)
        docling_version_used = docling_version()
        _write_cache(cache_file, document)
        cached = False

    parsed = ParsedFiling(
        doc_name=doc_name,
        document=document,
        pages=page_infos(document),
        pdf_sha256=pdf_sha256,
        docling_version=docling_version_used,
        cached=cached,
    )
    log_stage(
        "parse",
        (time.perf_counter() - started) * 1000,
        doc_name=doc_name,
        key=key,
        cached=cached,
        ocr=knobs.ocr,
        num_threads=knobs.num_threads,
        page_count=parsed.page_count,
    )
    return parsed


def _write_cache(cache_file: Path, document: DoclingDocument) -> None:
    """Cache the parsed document: serialized DoclingDocument through a scratch file."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    scratch = cache_file.with_suffix(".part")
    document.save_as_json(scratch, indent=2)
    scratch.replace(cache_file)


@lru_cache(maxsize=1)
def _docling_converter(knobs: ParsingKnobs) -> Any:
    """The PDF DocumentConverter for one knob set, built once: layout models load at most once."""
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=build_pipeline_options(knobs))
        }
    )


def _docling_pdf_parse(pdf: Path, knobs: ParsingKnobs) -> DoclingDocument:
    """The real parse seam: Docling conversion of one Filing PDF (CPU-bound)."""
    return _docling_converter(knobs).convert(pdf).document
