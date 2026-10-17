"""`python -m apps.eval` — evaluation runs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.eval",
        description="Run the eval set with a named config; the dense run is the stored baseline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the eval set and write the per-Question CSV.")
    run.add_argument("--config", default=None, help="Named config layered over the base config.")
    run.add_argument("--limit", type=int, default=None, help="Cap the Question count for fast iteration.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"apps.eval {args.command}: not implemented yet (thin scaffolding; wired by a later ticket)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
