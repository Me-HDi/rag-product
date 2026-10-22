"""Replay the retrieved top-k chunks for one eval Question — zero request cost.

The eval ledger (`results/eval/*.csv`, `stage_logs.jsonl`) records each retrieval's
identity (rank + doc_name + served page) but not the chunk bodies. This tool
reconstructs the full chunks for one eval Question:

1. the question text comes from `data/eval_set.json`;
2. its dense vector is replayed from `data/embed_cache.jsonl` (key
   `sha256(model + "\\0" + text)` — the same key every adapter uses), so NO
   embedding request is spent for a question the eval already answered;
3. one LOCAL Qdrant `query_points` call against the `docs_active` alias returns
   the deterministic top-k list with payloads (score, doc, page, section_path,
   text).

Determinism: replay answers match the eval-time retrieval while the collection
is stable (no re-ingest, no model swap, same alias target). Scores are recomputed
live — they were never stored. Nothing touches the hosted endpoint: this tool
is safe without quota.

Usage:
    uv run python replay_chunks_per_question.py financebench_id_01198
    uv run python replay_chunks_per_question.py financebench_id_00678 --limit 8 --verify

`--verify` cross-checks the replay against the (rank, doc, page) fingerprint the
ledger recorded for that Question in the dense-run CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import yaml  # repo dependency; mirrors how the adapters read the active model

QDRANT_URL = "http://localhost:6333"
EVAL_SET_PATH = Path("data/eval_set.json")
EMBED_CACHE_PATH = Path("data/embed_cache.jsonl")
CONFIG_PATH = Path("configs/default.yaml")
DENSE_CSV_PATH = Path("results/eval/default_dense.csv")
DEFAULT_ALIAS = "docs_active"
DEFAULT_LIMIT = 8


def load_question_text(financebench_id: str) -> str:
    """The Question's text, straight from the eval set."""
    data = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("questions", data.get("Questions", []))
    question = next((row for row in rows if row["financebench_id"] == financebench_id), None)
    if question is None:
        raise SystemExit(f"unknown financebench_id: {financebench_id}")
    return str(question["question"])


def embeddings_model() -> str:
    """The ACTIVE embedding model id (the same string the cache keys embed)."""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return str(config["embeddings"]["model"])


def cached_dense_vector(question_text: str, model: str) -> list[float]:
    """The Question's cached dense vector, or a clear error — never an API call."""
    key = hashlib.sha256((model + "\0" + question_text).encode("utf-8")).hexdigest()
    with EMBED_CACHE_PATH.open(encoding="utf-8") as cache:
        for line in cache:
            entry = json.loads(line)
            if entry["key"] == key:
                vector = entry["v"]
                if isinstance(vector, list) and vector:
                    return vector
                break
    raise SystemExit(
        "no cached embedding for this question text — replay impossible without "
        "spending quota; run one dense ask for it first"
    )


def stored_fingerprint(financebench_id: str) -> list[tuple[int, str, int]] | None:
    """The ledger's recorded (rank, doc, page) fingerprint from the dense CSV."""
    if not DENSE_CSV_PATH.exists():
        return None
    with DENSE_CSV_PATH.open(encoding="utf-8") as handle:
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


def top_chunks(vector: list[float], *, alias: str, limit: int) -> list[dict]:
    """The deterministic top-k list from Qdrant, payloads in (local, zero cost)."""
    request = urllib.request.Request(
        f"{QDRANT_URL}/collections/{alias}/points/query",
        json.dumps(
            {"query": vector, "using": "dense", "limit": limit, "with_payload": True}
        ).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())["result"]["points"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "financebench_id",
        help="eval Question to replay, e.g. financebench_id_00678",
    )
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="chunks (default 8)")
    parser.add_argument("--alias", default=DEFAULT_ALIAS, help=f"alias (default {DEFAULT_ALIAS})")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="cross-check the replay against the eval ledger",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    question_text = load_question_text(args.financebench_id)
    model = embeddings_model()
    vector = cached_dense_vector(question_text, model)
    chunks = top_chunks(vector, alias=args.alias, limit=args.limit)

    print(f"replay: {args.financebench_id} | model {model} | dims {len(vector)} (cache replay)")
    for rank, point in enumerate(chunks, start=1):
        payload = point["payload"]
        section = payload.get("section_path", [])
        section = ".".join(section) if isinstance(section, list) else str(section)
        doc = payload["doc_name"]
        page = payload["page"]
        print(f"{rank}. score={point['score']:.4f} {doc} p{page} | {section}")
        text = payload.get("text", "")
        print("\n    " + "\n    ".join(text.splitlines()) + "\n")

    if args.verify:
        stored = stored_fingerprint(args.financebench_id)
        if stored is None:
            print("verify: no ledger row for this Question — nothing to compare")
        else:
            replay = [
                (rank, point["payload"]["doc_name"], point["payload"]["page"])
                for rank, point in enumerate(chunks, start=1)
            ]
            status = "MATCH" if replay == stored[: len(replay)] else "DRIFT"
            print(f"verify: {status} | ledger recorded {stored}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
