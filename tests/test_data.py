"""Data-fetch contract: only missing benchmark files are fetched; a re-run fetches nothing.

The fetch seam is the injected `fetch(target, url)` callable, so no test touches the
network. The real fetcher's URLs and file load are shape-checked here; live downloads
are validated by the acceptance run.
"""

from rag_core.data import (
    DOC_INFO_FILE,
    DOWNLOADS,
    QUESTIONS_FILE,
    UPSTREAM_BASE,
    fetch_missing,
    load_jsonl,
)


def recording_fetch(calls: list):
    """A fetch seam that records (file, url) calls and writes recognizable content."""

    def fetch(target, url):
        calls.append((target.name, url))
        target.write_text('{"fetched": true}\n', encoding="utf-8")

    return fetch


def test_first_run_fetches_both_missing_files(tmp_path):
    calls: list = []

    fetched = fetch_missing(tmp_path, fetch=recording_fetch(calls))

    assert fetched == [QUESTIONS_FILE, DOC_INFO_FILE]
    assert [name for name, _ in calls] == [QUESTIONS_FILE, DOC_INFO_FILE]
    for name, _ in calls:
        assert (tmp_path / name).is_file()


def test_second_run_fetches_nothing(tmp_path):
    refusals: list = []

    def refusing_fetch(target, url):
        refusals.append(target.name)
        raise AssertionError("fetch must not run when the file is already present")

    fetch_missing(tmp_path, fetch=recording_fetch([]))

    assert fetch_missing(tmp_path, fetch=refusing_fetch) == []
    assert refusals == []


def test_partially_present_data_dir_fetches_only_the_missing_file(tmp_path):
    (tmp_path / DOC_INFO_FILE).write_text('{"seeded": true}\n', encoding="utf-8")
    calls: list = []

    fetched = fetch_missing(tmp_path, fetch=recording_fetch(calls))

    assert fetched == [QUESTIONS_FILE]
    assert [name for name, _ in calls] == [QUESTIONS_FILE]


def test_downloads_target_the_two_upstream_benchmark_files():
    assert set(DOWNLOADS) == {QUESTIONS_FILE, DOC_INFO_FILE}
    for name, url in DOWNLOADS.items():
        assert url == f"{UPSTREAM_BASE}/{name}"


def test_load_jsonl_parses_rows_and_skips_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")

    assert load_jsonl(path) == [{"a": 1}, {"a": 2}]
