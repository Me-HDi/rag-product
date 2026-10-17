"""`python -m apps.cli` — answering."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.cli",
        description="Answer a Question with inline citations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="Answer a question and show the citations.")
    ask.add_argument("question", nargs="?", default=None, help="The question text.")
    ask.add_argument("--config", default=None, help="Named config layered over the base config.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"apps.cli {args.command}: not implemented yet (thin scaffolding; wired by a later ticket)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
