"""The per-question report CSV behind the eval command (spec answer-verdict).

ONE derived artifact per (config, mode): `<config>_<mode>_report.csv` — a join
of the two append-only sources of truth on the judged pass's resumability key
`(financebench_id, mode)`: the deterministic ledger (`<config>_<mode>.csv`,
carrying the retrieval metrics + answer details) and the judge file
(`<config>_<mode>_judge.csv`, carrying one Answer Verdict per row). The report
is REWRITTEN in place every run and is never a source of truth: deleting it is
always safe, the join rebuilds it from the sources alone.

Column contract (spec Implementation Decisions, EXACT order): the deterministic
retrieval metrics + answer details, one `answer_verdict` cell, and Numeric
match. The ledger's `retrieved_docs` is deliberately dropped (doc names ride
inside the `doc:page` pairs of `retrieved_pages`). `answer_verdict` reads `n-a`
until that row has a verdict, so the surface renders at every staging state:

- a `--judge none` round: the verdict cell `n-a` on every row, details fully
  joined;
- mid-judging (a daily-quota 429 keeps judged rows and stops): the judged rows
  show their verdicts, the unjudged rows read `n-a`;
- a judge error (an out-of-set value, empty text): the judge file records that
  row `n-a`, and the report copies it;
- a refusal is a VERDICT (`refusal`), never `n-a`: a flagged refusal and a
  judge-called abstention carry the same class; only the judge spend differed.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rag_core.eval_summary import ANSWER_VERDICT_METRIC  # the judged metric's one owner

NA = "n-a"  # a verdict cell without a verdict yet (the judge file's n-a, kept local)

# The spec's REPORT CSV contract, EXACT and complete — the report carries no
# extra columns, so its header IS the contract. The one judge-file-riding cell
# (`answer_verdict`) sits between the ledger's answer details (gold_answer) and
# its numeric verdict (numeric_match) per the contract order. `retrieved_docs`
# is deliberately dropped from the ledger's contract: doc names ride inside
# `retrieved_pages`' `doc:page` pairs.
REPORT_COLUMNS = (
    "financebench_id",
    "mode",
    "config",
    "question",
    "type",
    "gold_doc",
    "gold_pages",
    "gold_served_pages",
    "retrieved_pages",
    "filing_hit",
    "any_gold_page_hit",
    "all_gold_pages_hit",
    "page_mrr",
    "insufficient",
    "answer",
    "gold_answer",
    ANSWER_VERDICT_METRIC,
    "numeric_match",
)

# The report cells that ride the judge file; every other cell rides the ledger.
JUDGED_CELLS = (ANSWER_VERDICT_METRIC,)


def report_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) report CSV the runner rewrites each round."""
    return Path(results_dir) / f"{config_name}_{mode}_report.csv"


def join_report_rows(
    base_rows: Sequence[Mapping[str, str]],
    judge_rows: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """The report rows: ledger rows in ledger order, verdicts joined by key.

    The join key is `(financebench_id, mode)`. A ledger row without its judge
    row (a `--judge none` round, a narrowed/stopped judged pass, or simply not
    yet judged) reads `n-a`; a judge row's `answer_verdict` copies the file
    verbatim — a real verdict, or the `n-a` the pass records for a judge error
    or empty text. Detail cells are the ledger row's own contract (rank order
    kept), and any ledger column beyond the contract (`retrieved_docs`) is
    dropped.
    """
    judged = {
        (str(row.get("financebench_id")), str(row.get("mode"))): row for row in judge_rows
    }
    rows: list[dict[str, str]] = []
    for base in base_rows:
        verdict = judged.get((str(base.get("financebench_id")), str(base.get("mode"))))
        row: dict[str, str] = {}
        for column in REPORT_COLUMNS:
            if column in JUDGED_CELLS:
                value = (verdict or {}).get(column)
                row[column] = str(value) if value not in (None, "") else NA
            else:
                row[column] = str(base.get(column) or "")
        rows.append(row)
    return rows


def write_report(
    results_dir: Path | str,
    config_name: str,
    mode: str,
) -> Path:
    """Derive one report from the (config, mode) sources and rewrite it in place.

    Reads the APPEND-ONLY sources — the ledger CSV and the judge file (the
    judging.py name contract; files absent yet read as empty, so a
    `--judge none` round with no judge file at all renders `answer_verdict`
    `n-a`) — joins them on `(financebench_id, mode)` through
    `join_report_rows`, and REWRITES `<config>_<mode>_report.csv` fresh (never
    appended). Safe at every staging state: mid-answer (partial ledger),
    mid-judging (partial judge file), and fully complete. Returns the report
    path for the run record.
    """
    from rag_core.eval import read_csv_rows  # lazy: the shared reader (import cycle)

    results_dir = Path(results_dir)
    rows = join_report_rows(
        read_csv_rows(results_dir / f"{config_name}_{mode}.csv"),
        read_csv_rows(results_dir / f"{config_name}_{mode}_judge.csv"),
    )
    path = report_path(results_dir, config_name, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=REPORT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    """Write one JSON object to ``path``, creating its parent directory first.

    Shared with the eval runner and the judged pass so the two artifact surfaces
    (canonical summary JSON, judged summary JSON) never drift in encoding —
    ticket 04's "one summary dict, both surfaces" rule holds here too.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
