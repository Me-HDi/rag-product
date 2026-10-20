"""`python -m apps.cli` — asking: the ask path over the live indexed corpus.

`ask <question>` runs the one-call pipeline behind `rag_core.pipeline.answer`:
retrieve against the `docs_active` alias (dense or RRF-fused hybrid), rerank
ONLY when the config enables it or `--rerank` forces this one call, build the
numbered-sources prompt, generate the cited answer (temperature 0, 429 backoff),
and print it. Flags: `--mode dense|hybrid` compares retrieval strategies on the
same question; `--top-k N` trades precision for recall per call;
`--show-chunks` prints every retrieved Chunk — rank, score, doc_name, served
page, snippet — so retrieval is diagnosed before the model is (spec user
stories 11–15).

Artifacts land under `results/ask/`: the per-stage JSONL (`stage_logs.jsonl`,
appended per run, ticket-01 conventions) and this run's `last_answer.json`
(question, config name, mode/top-k, the answer with its citations, the numbered
sources with full provenance, per-stage latencies).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from rag_core import pipeline
from rag_core.config import load_config
from rag_core.logging_setup import configure_run_logging, log_stage

ASK_RESULTS_DIR = Path("results/ask")  # run artifacts: stage logs + last_answer.json
SNIPPET_CHARS = 240  # --show-chunks prints this much of each chunk's text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.cli",
        description="Answer a Question over the indexed corpus, with inline citations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser(
        "ask",
        help="Answer a question and show the citations.",
        description="Retrieval + answering end to end: query the docs_active alias "
        "(dense or hybrid RRF fusion), optionally rerank (reranker.enabled decides; "
        "--rerank forces this call), generate the cited answer with temperature 0 "
        "and rate-limit backoff. Stage logs + last_answer.json land under "
        "results/ask/.",
    )
    ask.add_argument("question", help="The question text (quoted, positional).")
    ask.add_argument(
        "--config", default="default", help="Named config layered over the base config."
    )
    ask.add_argument(
        "--mode",
        choices=("dense", "hybrid"),
        default="dense",
        help="Retrieval mode: dense single-vector, or hybrid dense+sparse fused with RRF.",
    )
    ask.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override retrieval top-k for this call (config retrieval.top_k by default).",
    )
    ask.add_argument(
        "--rerank",
        action="store_true",
        default=False,
        help="Force the rerank stage on for THIS call (off by default: reranker.enabled "
        "decides otherwise, and it is false in config).",
    )
    ask.add_argument(
        "--show-chunks",
        action="store_true",
        default=False,
        help="Print every retrieved Chunk: rank, score, doc_name, served page, snippet.",
    )
    return parser


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The chunk's text collapsed to one line, cut at the limit."""
    collapsed = " ".join(text.split())
    return collapsed[:limit] + ("…" if len(collapsed) > limit else "")


def print_chunks(sources: Sequence[dict]) -> None:
    """One line per retrieved Chunk: rank, score, doc_name, served page, snippet."""
    print()
    print("retrieved chunks (rank | score | doc_name | served page | snippet):")
    for source in sources:
        score = "" if source["score"] is None else f"{source['score']:.4f}"
        print(
            f"[{source['rank']:>2}] {score:>7} {source['doc_name']} p{source['page']} | "
            f"{snippet(source['text'])}"
        )


def run_ask(args: argparse.Namespace) -> int:
    """One ask: pipeline.answer, then print + artifacts; stage logs under results/ask/."""
    ASK_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # non-ASCII answers (currency signs, math glyphs) must not crash a cp1252 console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    configure_run_logging(ASK_RESULTS_DIR / "stage_logs.jsonl")
    config = load_config(args.config)

    started = time.perf_counter()
    answer = pipeline.answer(
        args.question,
        config,
        mode=args.mode,
        top_k=args.top_k,
        rerank=True if args.rerank else None,  # None: the config gate decides (off by default)
    )
    wall_ms = (time.perf_counter() - started) * 1000
    log_stage(
        "ask",
        wall_ms,
        config=config.name,
        mode=args.mode,
        top_k=answer.top_k,
        reranked=answer.reranked,
        insufficient=answer.insufficient,
        citations=len(answer.citations),
    )

    print(answer.answer)
    if args.show_chunks:
        print_chunks(answer.sources)

    artifact_path = ASK_RESULTS_DIR / "last_answer.json"
    artifact_path.write_text(
        json.dumps(dataclasses.asdict(answer), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nlast answer -> {artifact_path}")
    configure_run_logging(None)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ask":
        return run_ask(args)
    print(f"apps.cli {args.command}: not implemented yet — wired by a later ticket")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
