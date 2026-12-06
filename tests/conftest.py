"""Test fixtures shared across the suite: the in-memory Filing behind the contracts."""

import os
from pathlib import Path

import pytest

from rag_core.parsing import ParsedFiling, page_infos
from tests.unit_filing import unit_document as _unit_document

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True, scope="session")
def _run_from_repo_root():
    """The app's paths (configs/, data/, results/) are cwd-relative by convention:
    pin the cwd so the suite passes from any directory pytest is launched in."""
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(previous)


@pytest.fixture()
def unit_parsed_filing():
    """The fixture Filing, parsed-without-PDF: ParsedFiling with per-page provenance."""
    document = _unit_document()
    return ParsedFiling(
        doc_name=document.name,
        document=document,
        pages=page_infos(document),
    )


@pytest.fixture()
def help_text(capsys, monkeypatch):
    """Render an app's `--help` in-process: `help_text(build_parser, "ingest")`.

    In-process keeps the suite fast (a fresh interpreter re-imports docling + ragas,
    ~9 s per call); one subprocess smoke test in test_apps covers the `-m` entrypoint.
    """
    monkeypatch.setenv("COLUMNS", "80")  # the width a piped `--help` renders at

    def render(build_parser, *argv: str) -> str:
        with pytest.raises(SystemExit) as exited:
            build_parser().parse_args([*argv, "--help"])
        assert exited.value.code == 0
        return capsys.readouterr().out

    return render
