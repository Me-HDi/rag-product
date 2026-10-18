"""Thin apps scaffolding: each app answers to --help and parses the eventual commands."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *argv],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_worker_help_lists_select_parse_ingest_and_alias():
    result = run("apps.worker", "--help")

    assert result.returncode == 0
    assert "select" in result.stdout
    assert "parse" in result.stdout
    assert "ingest" in result.stdout
    assert "alias" in result.stdout


def test_worker_parse_help_parses_and_advertises_the_pipeline():
    result = run("apps.worker", "parse", "--help")

    assert result.returncode == 0
    assert "parse cache" in result.stdout


def test_worker_select_help_parses():
    result = run("apps.worker", "select", "--help")

    assert result.returncode == 0


def test_worker_select_command_is_parsed_without_options():
    from apps.worker.__main__ import build_parser

    args = build_parser().parse_args(["select"])

    assert args.command == "select"


def test_worker_parse_command_is_parsed_without_options():
    from apps.worker.__main__ import build_parser

    args = build_parser().parse_args(["parse"])

    assert args.command == "parse"
    assert args.config == "default"


def test_cli_help_lists_ask():
    result = run("apps.cli", "--help")

    assert result.returncode == 0
    assert "ask" in result.stdout


def test_eval_run_help_parses():
    result = run("apps.eval", "run", "--help")

    assert result.returncode == 0
    assert "--limit" in result.stdout
