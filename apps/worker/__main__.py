"""`python -m apps.worker` — ingest and collection-alias control."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.worker",
        description="Ingest the doc-selection list Filings and control the docs_active alias.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Parse, chunk and embed the Filings; replace stale points.")
    ingest.add_argument("--config", default=None, help="Named config layered over the base config.")
    alias = sub.add_parser("alias", help="Switch the docs_active alias without re-ingesting.")
    alias.add_argument("--config", default=None, help="Named config layered over the base config.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"apps.worker {args.command}: not implemented yet (thin scaffolding; wired by a later ticket)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
