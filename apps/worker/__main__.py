"""`python -m apps.worker` — corpus management: select, ingest and alias control.

`select` is the entry this ticket wires: fetch the two FinanceBench question-data JSONLs
into git-ignored `data/` (only missing files), derive the greedy 20-Filing doc-selection
list, write the `configs/docs_20.txt` and `data/eval_set.json` artifacts, and print the
covered-Question count so the 74/150 milestone figure is visible on every run.
`ingest`/`alias` (stubs for now) are filled by the store/ingest ticket.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

from rag_core import data, selection
from rag_core.logging_setup import log_stage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.worker",
        description="Manage the milestone corpus: fetch question data, derive the "
        "doc-selection list, ingest Filings and control the docs_active alias.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser(
        "select",
        help="Fetch question data, derive the 20-Filing doc-selection list and the eval set.",
    )
    select.add_argument(
        "--config", default="default", help="Named config layered over the base config."
    )
    ingest = sub.add_parser(
        "ingest", help="Parse, chunk and embed the Filings; replace stale points."
    )
    ingest.add_argument("--config", default=None, help="Named config layered over the base config.")
    alias = sub.add_parser("alias", help="Switch the docs_active alias without re-ingesting.")
    alias.add_argument("--config", default=None, help="Named config layered over the base config.")
    return parser


def run_select(args: argparse.Namespace) -> int:
    """Fetch → derive → write artifacts → stage-log; prints the covered-Question count."""
    started = time.perf_counter()
    fetched = data.fetch_missing()
    log_stage(
        "fetch",
        (time.perf_counter() - started) * 1000,
        config=args.config,
        fetched=fetched,
        already_present=[name for name in data.DOWNLOADS if name not in fetched],
    )

    questions = data.load_jsonl(data.DATA_DIR / data.QUESTIONS_FILE)

    started = time.perf_counter()
    doc_selection = selection.greedy_selection(questions)
    covered = selection.covered_questions(questions, doc_selection)
    selection.write_docs_list(selection.DOC_SELECTION_LIST, doc_selection)
    selection.write_eval_set(selection.EVAL_SET_PATH, covered)
    log_stage(
        "select",
        (time.perf_counter() - started) * 1000,
        config=args.config,
        picks=doc_selection,
        covered=len(covered),
        total=len(questions),
        docs_list=str(selection.DOC_SELECTION_LIST),
        eval_set=str(selection.EVAL_SET_PATH),
    )

    print(f"covered {len(covered)}/{len(questions)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "select":
        return run_select(args)
    print(f"apps.worker {args.command}: not implemented yet — wired by a later ticket")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
