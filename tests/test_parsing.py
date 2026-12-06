"""Fetch- and parse-cache contracts for Filing PDFs; no test touches PDFs or network.

The fetch seam is the injected `fetch(target, url)` callable and the parse seam the
injected `parse(pdf) -> DoclingDocument`, so unit tests are offline. The real stubborn
fetcher's retry/UA behavior and the real parse stage logs (`cached: true` on cache
hits — the acceptance hook that a re-chunk run re-parses nothing) are shaped here;
live downloads and real Docling parses are validated by the acceptance run.
"""

import io
import json
import logging
import urllib.error
from collections.abc import Sequence
from pathlib import Path

import pytest
from docling.datamodel.pipeline_options import AcceleratorDevice, TableFormerMode
from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    PageItem,
    Size,
    TableCell,
    TableData,
)

from rag_core import parsing
from rag_core.config import load_config
from rag_core.logging_setup import JsonLineFormatter, stage_logger
from rag_core.parsing import (
    ParsedFiling,
    ParsingKnobs,
    build_pipeline_options,
    fetch_pdfs,
    page_infos,
    page_text,
    parse_filing,
    stubborn_http_fetch,
)
from tests.unit_filing import provenance


@pytest.fixture()
def staged():
    """Capture log_stage output through the public stage logger with a scratch sink."""
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(JsonLineFormatter())
    stage_logger.addHandler(handler)
    try:
        yield buffer
    finally:
        stage_logger.removeHandler(handler)
        handler.close()


def fake_parse(document: DoclingDocument):
    """A parse seam recording every call; each call would be a re-parse to catch."""
    calls: list[Path] = []

    def parse(pdf_path: Path) -> DoclingDocument:
        calls.append(pdf_path)
        return document

    parse.calls = calls  # type: ignore[attr-defined]
    return parse


def seed_pdf(data_dir: Path, doc_name: str, content: bytes = b"%PDF-1.4 unit") -> Path:
    pdf_dir = data_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf = pdf_dir / f"{doc_name}.pdf"
    pdf.write_bytes(content)
    return pdf


def write_doc_info(tmp_path, rows: Sequence[dict]):
    """Seed the upstream document-information JSONL (as `data.load_jsonl` would read it)."""
    lines = "\n".join(_as_json(row) for row in rows)
    (tmp_path / parsing.DOC_INFO_FILE).write_text(lines + "\n", encoding="utf-8")


def _as_json(row: dict) -> str:
    return json.dumps(row, ensure_ascii=True)


def recording_fetch(calls: list):
    """A fetch seam that records (file-name, url) calls and writes recognizable bytes."""

    def fetch(target, url):
        calls.append((target.name, url))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"%PDF-fake " + url.encode("utf-8"))

    return fetch


def test_first_run_fetches_only_filing_pdfs_missing_from_data(tmp_path):
    write_doc_info(
        tmp_path,
        [
            {"doc_name": "AMD_2022_10K", "doc_link": "https://mirrors.example/amd.pdf"},
            {"doc_name": "3M_2023Q2_10Q", "doc_link": "https://mirrors.example/3m.pdf"},
        ],
    )
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "AMD_2022_10K.pdf").write_bytes(b"%PDF-1.4 already fetched")
    calls: list = []

    report = fetch_pdfs(
        ["AMD_2022_10K", "3M_2023Q2_10Q"],
        data_dir=tmp_path,
        fetch=recording_fetch(calls),
    )

    assert [name for name, _ in calls] == ["3M_2023Q2_10Q.pdf"]
    assert calls[0][1] == "https://mirrors.example/3m.pdf"
    assert report.fetched == ["3M_2023Q2_10Q"]
    assert report.already_present == ["AMD_2022_10K"]
    assert (tmp_path / "pdfs" / "3M_2023Q2_10Q.pdf").read_bytes() == b"%PDF-fake https://mirrors.example/3m.pdf"


def test_second_run_fetches_nothing(tmp_path):
    write_doc_info(
        tmp_path,
        [{"doc_name": "AMD_2022_10K", "doc_link": "https://mirrors.example/amd.pdf"}],
    )
    refusals: list = []

    def refusing_fetch(target, url):  # any call here is a missing-only regression bug
        refusals.append(target.name)
        raise AssertionError("fetch must not run when the PDF is already present")

    fetch_pdfs(["AMD_2022_10K"], data_dir=tmp_path, fetch=recording_fetch([]))

    report = fetch_pdfs(["AMD_2022_10K"], data_dir=tmp_path, fetch=refusing_fetch)

    assert report.fetched == []
    assert report.already_present == ["AMD_2022_10K"]
    assert refusals == []


def test_fetch_report_names_filings_with_no_doc_link_row(tmp_path):
    write_doc_info(tmp_path, [{"doc_name": "OTHER_2020_10K", "doc_link": "https://x/y.pdf"}])
    calls: list = []

    report = fetch_pdfs(
        ["AMD_2022_10K", "OTHER_2020_10K"], data_dir=tmp_path, fetch=recording_fetch(calls)
    )

    # AMD has no doc_link row: reported and skipped, never guessed; the Filing that
    # does have one is fetched normally.
    assert [name for name, _ in calls] == ["OTHER_2020_10K.pdf"]
    assert report.fetched == ["OTHER_2020_10K"]
    assert report.already_present == []
    assert report.missing_doc_link == ["AMD_2022_10K"]


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://mirrors.example/x.pdf", code, "err", None, None)


def test_stubborn_fetch_switches_to_browser_user_agent_after_a_403(tmp_path):
    user_agents: list[str] = []
    attempt = {"n": 0}

    def headers_eff(headers: dict | None) -> str:
        return (headers or {}).get("User-Agent", "")

    def once_403(target, url, *, headers=None):
        user_agents.append(headers_eff(headers))
        attempt["n"] += 1
        if attempt["n"] == 1:
            raise http_error(403)
        target.write_bytes(b"%PDF-1.4 ok")

    sleeps: list[float] = []

    stubborn_http_fetch(
        tmp_path / "x.pdf",
        "https://mirrors.example/x.pdf",
        attempts=3,
        sleep=sleeps.append,
        fetch=once_403,
    )

    assert user_agents == [parsing._USER_AGENT, parsing._BROWSER_USER_AGENT]
    assert (tmp_path / "x.pdf").read_bytes() == b"%PDF-1.4 ok"


def test_stubborn_fetch_retries_urls_and_5xx_errors_then_raises_the_last(tmp_path):
    failures: list[str] = []

    def always_network_error(target, url, *, headers=None):
        failures.append("urlopen")
        raise urllib.error.URLError("name or service not known")

    sleeps: list[float] = []


    with pytest.raises(urllib.error.URLError):
        stubborn_http_fetch(
            tmp_path / "x.pdf",
            "https://mirrors.example/x.pdf",
            attempts=3,
            sleep=sleeps.append,
            fetch=always_network_error,
        )

    assert len(failures) == 3
    assert len(sleeps) == 2  # backoff between attempts, not after the last raise


def test_stubborn_fetch_gives_up_immediately_on_permanent_client_errors(tmp_path):
    def not_found(target, url, *, headers=None):
        raise http_error(404)

    sleeps: list[float] = []


    with pytest.raises(urllib.error.HTTPError, match="404"):
        stubborn_http_fetch(
            tmp_path / "x.pdf",
            "https://mirrors.example/x.pdf",
            attempts=3,
            sleep=sleeps.append,
            fetch=not_found,
        )

    assert sleeps == []


def test_missing_pdf_raises_a_fetch_first_error_not_an_opaque_crash(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch"):
        parse_filing("AMD_2022_10K", data_dir=tmp_path, cache_dir=tmp_path / "cache")


def test_first_parse_reparses_and_caches_while_second_loads_the_cache(tmp_path, staged):
    seed_pdf(tmp_path, "AMD_2022_10K")
    parse = fake_parse(DoclingDocument(name="amdk"))
    cache_dir = tmp_path / "parse_cache"

    first = parse_filing("AMD_2022_10K", data_dir=tmp_path, cache_dir=cache_dir, parse=parse)
    second = parse_filing("AMD_2022_10K", data_dir=tmp_path, cache_dir=cache_dir, parse=parse)

    assert len(parse.calls) == 1  # the second run parsed nothing
    assert first.doc_name == second.doc_name == "AMD_2022_10K"
    assert (first.cached, second.cached) == (False, True)
    assert cache_dir.glob("*.json")  # the parse cache actually stored the document

    records = [json.loads(line) for line in staged.getvalue().splitlines()]
    assert [record["stage"] for record in records] == ["parse", "parse"]
    assert [record["cached"] for record in records] == [False, True]
    assert {record["doc_name"] for record in records} == {"AMD_2022_10K"}
    assert len({record["key"] for record in records}) == 1  # one stable filing identity


def test_cache_key_pins_filing_identity_doc_name_pdf_sha_and_docling(tmp_path, staged):
    pdf = seed_pdf(tmp_path, "AMD_2022_10K", b"%PDF-1.4 alpha version")
    parse = fake_parse(DoclingDocument(name="amdk"))

    parsing.parse_filing(
        "AMD_2022_10K", data_dir=tmp_path, cache_dir=tmp_path / "cache", parse=parse
    )

    records = [json.loads(line) for line in staged.getvalue().splitlines()]
    key = records[0]["key"]
    sha = parsing.file_sha256(pdf)
    pdf_digested = f"{sha[:16]}"
    assert records[0]["doc_name"] == "AMD_2022_10K"
    assert f"-{pdf_digested}-" in key
    assert key == parsing.parse_cache_key(
        "AMD_2022_10K", sha, docling_version=parsing.docling_version()
    )
    cache_file = next((tmp_path / "cache").glob("*.json"))
    assert cache_file.name == f"{key}.json"


def test_parse_cache_identity_follows_the_pdf_bytes(tmp_path):
    """A different PDF is a different Filing identity: no cache hit across content."""
    parse = fake_parse(DoclingDocument(name="amdk"))
    cache_dir = tmp_path / "cache"

    seed_pdf(tmp_path, "AMD_2022_10K", b"%PDF-1.4 first bytes")
    parse_filing("AMD_2022_10K", data_dir=tmp_path, cache_dir=cache_dir, parse=parse)

    seed_pdf(tmp_path, "AMD_2022_10K", b"%PDF-1.4 replaced bytes")
    parse_filing("AMD_2022_10K", data_dir=tmp_path, cache_dir=cache_dir, parse=parse)

    assert len(parse.calls) == 2  # identity changed: the cache may not answer for it


# --- the fallback doc_links: ir mirrors retire hosts; substitutes keep the corpus whole


def test_fetch_falls_back_when_the_primary_doc_link_url_fails(tmp_path):
    write_doc_info(
        tmp_path,
        [{"doc_name": "PEPSICO_2022_10K", "doc_link": "https://mirrors.example/pep.pdf"}],
    )
    urls_tried: list[str] = []
    fallback = parsing.FALLBACK_DOC_LINKS["PEPSICO_2022_10K"]

    def primary_fails_fallback_wins(target, url):
        urls_tried.append(url)
        if url == fallback:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"%PDF-1.4 from the fallback")
            return
        raise http_error(403)

    report = fetch_pdfs(
        ["PEPSICO_2022_10K"], data_dir=tmp_path, fetch=primary_fails_fallback_wins
    )

    assert urls_tried == ["https://mirrors.example/pep.pdf", fallback]
    assert report.fetched == ["PEPSICO_2022_10K"]
    assert report.errors == []
    assert (tmp_path / "pdfs" / "PEPSICO_2022_10K.pdf").read_bytes() == (
        b"%PDF-1.4" + b" from the fallback"
    )


def test_fetch_records_the_error_when_every_source_fails(tmp_path):
    write_doc_info(
        tmp_path,
        [{"doc_name": "PEPSICO_2022_10K", "doc_link": "https://mirrors.example/pep.pdf"}],
    )

    def always_fails(target, url):
        raise http_error(403)

    report = fetch_pdfs(["PEPSICO_2022_10K"], data_dir=tmp_path, fetch=always_fails)

    assert report.fetched == []
    assert len(report.errors) == 1
    assert report.errors[0]["doc_name"] == "PEPSICO_2022_10K"
    assert "403" in report.errors[0]["error"]
    assert (tmp_path / "pdfs" / "PEPSICO_2022_10K.pdf").exists() is False


@pytest.mark.data
def test_every_doc_on_the_selection_list_has_a_doc_link_or_a_fallback():
    """The live corpus stays whole: no doc-name may fetch as unknown forever.

    Validates the committed dataset index (data/financebench_document_information.jsonl)
    against the playlist, not code: marked `data`."""
    playlist = [line.strip() for line in open("configs/docs_20.txt", encoding="utf-8")]
    links = parsing.load_doc_links()

    for doc_name in playlist:
        assert doc_name in links or doc_name in parsing.FALLBACK_DOC_LINKS, doc_name


# --- parse knobs: local pipeline performance settings, config-driven (ADR-0001 spirit) --


def test_pipeline_options_builder_maps_knobs_to_the_docling_pipeline():
    options = build_pipeline_options(
        ParsingKnobs(ocr=False, table_mode="accurate", num_threads=12)
    )

    assert options.do_ocr is False
    assert options.do_table_structure is True  # tables carry the numbers; structure stays on
    assert options.table_structure_options.mode == TableFormerMode.ACCURATE
    assert options.accelerator_options.num_threads == 12
    assert options.accelerator_options.device == AcceleratorDevice.CPU

    other = build_pipeline_options(ParsingKnobs(ocr=True, table_mode="fast", num_threads=2))
    assert other.do_ocr is True
    assert other.table_structure_options.mode == TableFormerMode.FAST
    assert other.accelerator_options.num_threads == 2


def test_parsing_knobs_read_the_config_block_with_defaults_for_missing_keys():
    defaults = ParsingKnobs()
    assert ParsingKnobs.from_config(None) == defaults
    assert ParsingKnobs.from_config({}) == defaults
    assert ParsingKnobs.from_config({"ocr": True}) == ParsingKnobs(
        ocr=True, table_mode=defaults.table_mode, num_threads=defaults.num_threads
    )
    assert ParsingKnobs.from_config({"num_threads": 0}) == defaults  # falsey never disables


def test_base_config_carries_the_parsing_block_wired_to_the_knob_defaults():
    block = load_config("default")["parsing"]
    defaults = parsing.ParsingKnobs()
    assert block["ocr"] == defaults.ocr
    assert block["table_mode"] == defaults.table_mode
    assert "num_threads" not in block  # unset: every machine resolves to its own core count
    assert parsing.ParsingKnobs.from_config(block) == defaults


def test_parse_stage_log_carries_the_knobs_stemming_from_config(tmp_path, staged):
    seed_pdf(tmp_path, "AMD_2022_10K")
    parse = fake_parse(DoclingDocument(name="amdk"))

    parse_filing(
        "AMD_2022_10K",
        data_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        parse=parse,
        parsing_config={"ocr": True, "table_mode": "fast", "num_threads": 3},
    )

    record = json.loads(staged.getvalue().splitlines()[0])
    assert record["stage"] == "parse"
    assert (record["ocr"], record["num_threads"]) == (True, 3)
    assert record["cached"] is False  # the cache marker keeps its joint headline spot


# --- page text completeness: the benchmark's evidence lives inside tables too ----


def test_page_text_includes_table_cell_text_on_the_page(unit_parsed_filing):
    """Table content is page text: DigestCell items never appeared in page_text before."""
    document = DoclingDocument(name="unit_doc")
    document.pages[1] = PageItem(page_no=1, size=Size(width=100.0, height=100.0))
    document.pages[2] = PageItem(page_no=2, size=Size(width=100.0, height=100.0))
    def cell(text: str, row: int, col: int) -> TableCell:
        return TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=col,
            end_col_offset_idx=col + 1,
        )

    data = TableData(
        num_rows=2,
        num_cols=2,
        table_cells=[
            cell("Cash and cash equivalents", 0, 0),
            cell("$ 2,605", 0, 1),
            cell("Accounts receivable", 1, 0),
            cell("$ 25,332", 1, 1),
        ],
    )
    document.add_table(
        data=data,
        prov=provenance(page_no=2),
        label=DocItemLabel.TABLE,
    )
    parsed = ParsedFiling(doc_name="unit_doc", document=document, pages=page_infos(document))

    page2 = page_text(parsed, 2)

    assert "Cash and cash equivalents" in page2
    assert "$ 2,605" in page2
    assert "Accounts receivable" in page2
    assert page_text(parsed, 1) == ""  # page 1 keeps its own text only
