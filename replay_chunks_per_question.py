"""Replay the retrieved top-k chunks for one eval Question — zero request cost.

The eval ledger (`results/eval/*.csv`, `stage_logs.jsonl`) records each retrieval's
identity (rank + doc_name + served page) but not the chunk bodies. This tool
reconstructs the full chunks for one eval Question by running the repo's own
retrieval engine (`rag_core.retrieval.Retriever`) EXACTLY as the eval pipeline
does — same config, same alias, same fusion — in BOTH modes:

- **dense**: the query is embedded through the active embeddings adapter, whose
  EmbedCache replays every question the eval already asked — zero hosted calls;
- **hybrid**: the same cached dense vector PLUS the client-side BM25 sparse
  vector (local `Qdrant/bm25` with IDF — never an HTTP call), fused through the
  same Query API prefetch + RRF the eval run used.

Scores are recomputed live — they were never stored. Determinism and its one
known limit: the replay is run-to-run stable; dense matches the ledger exactly
(compare with `--verify` against the `results/eval/<config>_<mode>.csv`
fingerprint of the chosen mode's run). Hybrid additionally has EQUAL fused RRF
scores, and Qdrant may order equal-score candidates differently across service
restarts — the tool reports this as SET-MATCH (same chunks, different order inside
one tie group); rank-blind metrics (any/all hit@k) are unaffected there, and only
page-MRR can shift within such a group.

Usage:
    uv run python replay_chunks_per_question.py financebench_id_01198
    uv run python replay_chunks_per_question.py financebench_id_00678 --mode hybrid --verify

`--verify` cross-checks the replay against the (rank, doc, page) fingerprint the
ledger recorded for that Question in the `results/eval/<config>_<mode>.csv` row.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rag_core.config import load_config
from rag_core.retrieval import retriever_from_config

RESULTS_EVAL_DIR = Path("results") / "eval"
EVAL_SET_PATH = Path("data/eval_set.json")
MODES = ("dense", "hybrid")
DEFAULT_CONFIG = "default"
DEFAULT_LIMIT = 8


def load_question_text(financebench_id: str) -> str:
    """The Question's text, straight from the eval set."""
    data = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("questions", data.get("Questions", []))
    question = next((row for row in rows if row["financebench_id"] == financebench_id), None)
    if question is None:
        raise SystemExit(f"unknown financebench_id: {financebench_id}")
    return str(question["question"])


def stored_fingerprint(
    financebench_id: str, *, config_name: str, mode: str
) -> list[tuple[int, str, int]] | None:
    """The ledger's recorded (rank, doc, page) fingerprint for this mode's run."""
    csv_path = RESULTS_EVAL_DIR / f"{config_name}_{mode}.csv"
    if not csv_path.exists():
        return None
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["financebench_id"] != financebench_id:
                continue
            fingerprint: list[tuple[int, str, int]] = []
            for rank, item in enumerate(row["retrieved_pages"].split(";"), start=1):
                doc, _, page = item.rpartition(":")
                if doc and page:
                    fingerprint.append((rank, doc, int(page)))
            return fingerprint
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "financebench_id",
        help="eval Question to replay, e.g. financebench_id_00678",
    )
    parser.add_argument(
        "--mode", default="dense", choices=MODES, help="retrieval mode (default dense)"
    )
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="chunks (default 8)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="config name (default 'default')")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="cross-check the replay against the eval ledger",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    question_text = load_question_text(args.financebench_id)
    config = load_config(args.config)
    retriever = retriever_from_config(config)
    chunks = retriever.retrieve(question_text, mode=args.mode, top_k=args.limit)

    print(f"replay: {args.financebench_id} | mode {args.mode} | config {args.config} | 0 requests")
    for rank, chunk in enumerate(chunks, start=1):
        section = chunk.section_path
        section = ".".join(section) if isinstance(section, list) else str(section)
        score = f"{chunk.score:.4f}" if chunk.score is not None else "-"
        print(f"{rank}. score={score} {chunk.doc_name} p{chunk.page} | {section}")
        print("\n    " + "\n    ".join(chunk.text.splitlines()) + "\n")

    if args.verify:
        stored = stored_fingerprint(args.financebench_id, config_name=args.config, mode=args.mode)
        if stored is None:
            print("verify: no ledger row for this Question/mode — nothing to compare")
        else:
            replay = [
                (rank, chunk.doc_name, chunk.page) for rank, chunk in enumerate(chunks, start=1)
            ]
            replay_pairs = sorted((doc, page) for _, doc, page in replay)
            stored_pairs = sorted((doc, page) for _, doc, page in stored)
            if replay == stored[: len(replay)]:
                print("verify: EXACT-MATCH (identical ranks, order included)")
            elif replay_pairs == stored_pairs:
                print(
                    "verify: SET-MATCH — same chunks, different order. RRF fusion ties "
                    "(equal fused scores) may resolve in a different order across Qdrant "
                    "restarts; rank-blind metrics (any/all hit@k) are unaffected, "
                    "rank-sensitive MRR can shift within one tie group."
                )
            else:
                print(f"verify: DRIFT | ledger recorded {stored}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
