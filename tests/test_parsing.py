"""Fetch-contract for Filing PDFs: only missing files are fetched; a re-run fetches nothing.

The fetch seam is the injected `fetch(target, url)` callable, so no test touches the
network. The real stubborn fetcher's retry/UA behavior is unit-tested below with fake
fetches; live downloads are validated by the acceptance run.
"""

import urllib.error
from collections.abc import Sequence

from rag_core import parsing
from rag_core.parsing import fetch_pdfs, stubborn_http_fetch


def write_doc_info(tmp_path, rows: Sequence[dict]):
    """Seed the upstream document-information JSONL (as `data.load_jsonl` would read it)."""
    lines = "\n".join(_as_json(row) for row in rows)
    (tmp_path / parsing.DOC_INFO_FILE).write_text(lines + "\n", encoding="utf-8")


def _as_json(row: dict) -> str:
    import json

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

    import pytest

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

    import pytest

    with pytest.raises(urllib.error.HTTPError, match="404"):
        stubborn_http_fetch(
            tmp_path / "x.pdf",
            "https://mirrors.example/x.pdf",
            attempts=3,
            sleep=sleeps.append,
            fetch=not_found,
        )

    assert sleeps == []
