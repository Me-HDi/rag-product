"""The eval summary surfaces (spec answer-verdict): ONE summary dict, three ways.

`rag_core.eval.summarize` aggregates a (config, mode) ledger into the ONE
summary dict — deterministic metrics per Question type plus overall. A judged
pass folds the Answer Verdict `judge` block under the dict's `judge` key (per
Question type + overall: the three verdict counts, the n-a count, and Accuracy /
Refusal rate / Incorrect rate each with its judged count). A `--judge none`
round rewrites the dict WITHOUT that key; the renderers here tolerate both
shapes.

This module renders that dict:

- the canonical summary JSON is the dict itself, written verbatim by the pass
  that last owned it (the deterministic-only pass or the judged pass);
- the HUMAN summary CSV `<config>_<mode>_summary.csv` — a row per Question
  type plus `overall`, each rate at 4dp with its judged count beside it;
- the ONE console table (`format_summary`) — the same column set as the CSV,
  so a staged window's reading needs no separate judged side block.

The three rates share the judged denominator: Accuracy = `correct / judged`,
Refusal rate = `refusal / judged`, Incorrect rate = `incorrect / judged`. They
sum to 1 whenever the group has judged rows. `n` stays the count of all rows in
the group. The CSV is a DERIVED artifact: rewritten fresh every round, never
appended and never the source of truth (the ledger and the judge file stay
sources; the JSON stays canonical). An absent rate renders `n-a` in the CSV and
`-` in the console — never a zero amount that the round cannot support — while
its judged count renders `0`.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

NA = "n-a"  # an absent rate cell (the repo's universal not-applicable mark)

# The summary CSV column contract, exact and ordered: the row label first, the
# deterministic block (n beside the rate columns; page_mrr + its covered ranked
# count), then the three Answer Verdict rates each with its judged denominator.
SUMMARY_COLUMNS: tuple[str, ...] = (
    "question_type",
    "n",
    "filing",
    "any_pg",
    "all_pg",
    "page_mrr",
    "page_mrr_ranked",
    "accuracy",
    "accuracy_judged",
    "refusal_rate",
    "refusal_rate_judged",
    "incorrect_rate",
    "incorrect_rate_judged",
)

# The Answer Verdict vocabulary (GLOSSARY.md): the three verdicts in glossary
# order and the one judged metric's name, owned here. Every consumer — the
# prompt, the judged pass, the judge file, the report, and both summary
# renderers — imports these and never restates a literal.
VERDICTS = ("correct", "incorrect", "refusal")
ANSWER_VERDICT_METRIC = "answer_verdict"

# The judged-metric tuple keeps one owner beside the vocabulary. The verdict
# block below is the metric's shape; the tuple is the name future surfaces
# iterate.
JUDGED_METRICS = (ANSWER_VERDICT_METRIC,)

# The three rates, in the summary CSV's order. Each rate's judged denominator
# is the same count: the rows in the group with a verdict.
RATE_COLUMNS: tuple[str, ...] = ("accuracy", "refusal_rate", "incorrect_rate")


def summary_json_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) canonical summary JSON (the summary dict verbatim)."""
    return Path(results_dir) / f"{config_name}_{mode}_summary.json"


def summary_csv_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) human summary CSV rendered from the summary dict."""
    return Path(results_dir) / f"{config_name}_{mode}_summary.csv"


# --- the judged block --------------------------------------------------------


def judge_block(
    ledger_rows: Sequence[Mapping[str, Any]],
    judge_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The canonical `judge` block: verdict counts and three rates per group.

    Ledger rows define the groups (`type`, plus `overall`) and the row universe:
    a row with no judge-file row counts `na`, never a fake verdict. Judge rows
    join on `(financebench_id, mode)`; a stray judge row without a ledger row is
    ignored. `judged` is the sum of the three verdict counts (the shared
    denominator), `na` counts the rows without a verdict, and each rate is
    `count / judged` — `None` when `judged` is 0.
    """
    verdicts = {
        (str(row.get("financebench_id")), str(row.get("mode"))): str(
            row.get("answer_verdict") or ""
        )
        for row in judge_rows
        if row.get("financebench_id")
    }
    by_type: dict[str, list[str]] = defaultdict(list)
    for row in ledger_rows:
        key = (str(row.get("financebench_id")), str(row.get("mode")))
        by_type[str(row.get("type") or "")].append(verdicts.get(key, ""))

    def _group(values: Sequence[str]) -> dict[str, Any]:
        counts = {verdict: 0 for verdict in VERDICTS}
        na = 0
        for value in values:
            if value in counts:
                counts[value] += 1
            else:
                na += 1
        judged = sum(counts.values())

        def _rate(count: int) -> float | None:
            return (count / judged) if judged else None

        return {
            "answer_verdict": {**counts, "na": na},
            "accuracy": {"rate": _rate(counts["correct"]), "judged": judged, "na": na},
            "refusal_rate": {
                "rate": _rate(counts["refusal"]),
                "judged": judged,
                "na": na,
            },
            "incorrect_rate": {
                "rate": _rate(counts["incorrect"]),
                "judged": judged,
                "na": na,
            },
        }

    return {
        "by_question_type": {
            question_type: _group(values)
            for question_type, values in sorted(by_type.items())
        },
        "overall": _group([value for values in by_type.values() for value in values]),
    }


def _judged_group(
    summary: Mapping[str, Any], question_type: str
) -> Mapping[str, Any] | None:
    """The judged block's group for one question_type (`overall` included), or
    None when no judged pass has touched this round yet."""
    judge = summary.get("judge") or {}
    if question_type == "overall":
        return judge.get("overall") or None
    return (judge.get("by_question_type") or {}).get(question_type) or None


def _rate_entry(group: Mapping[str, Any] | None, metric: str) -> Mapping[str, Any]:
    """One rate's `{rate, judged, na}` entry (empty when the group is absent)."""
    return (group or {}).get(metric) or {}


def _rate_value(group: Mapping[str, Any] | None, metric: str) -> float | None:
    """One rate's proportion, or None when the group has no judged rows."""
    return _rate_entry(group, metric).get("rate")


def _rate_judged(group: Mapping[str, Any] | None, metric: str) -> int:
    """The count of rows behind one rate (0 when nothing was judged)."""
    return int(_rate_entry(group, metric).get("judged") or 0)


def _mean_cell(value: Any) -> str:
    """One 0..1 proportion cell: 4 decimal places, or the absent mark."""
    return NA if value is None else f"{float(value):.4f}"


def _row(
    question_type: str,
    block: Mapping[str, Any],
    judged: Mapping[str, Any] | None,
) -> dict[str, str]:
    """One summary CSV row from the ONE summary dict's two group blocks."""
    row: dict[str, str] = {"question_type": question_type, "n": str(block["questions"])}
    for json_key, column in (
        ("filing_hit", "filing"),
        ("any_gold_page_hit", "any_pg"),
        ("all_gold_pages_hit", "all_pg"),
    ):
        row[column] = _mean_cell(block[json_key])
    row["page_mrr"] = _mean_cell(block["page_mrr"])
    row["page_mrr_ranked"] = str(block["page_mrr_ranked"])
    for metric in RATE_COLUMNS:
        row[metric] = _mean_cell(_rate_value(judged, metric))
        row[f"{metric}_judged"] = str(_rate_judged(judged, metric))
    return row


def _groups(summary: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """The dict's groups in render order: the Question types sorted, overall last."""
    groups = list(sorted((summary.get("by_question_type") or {}).items()))
    groups.append(("overall", summary["overall"]))
    return groups


def write_summary_csv(path: Path | str, summary: Mapping[str, Any]) -> Path:
    """Write the human summary CSV from the ONE summary dict — header always.

    Derived surface: the file is REWRITTEN in place on every round, mirroring
    the canonical JSON written by the same pass from the same dict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=SUMMARY_COLUMNS, extrasaction="raise")
        writer.writeheader()
        for question_type, block in _groups(summary):
            judged = _judged_group(summary, question_type)
            writer.writerow(_row(question_type, block, judged))
    return path


# --- the ONE console table ---------------------------------------------------


def _rate_cell(value: float | None) -> str:
    """One rate cell for the console: a percentage, or `-` when absent."""
    return format(value * 100, ".1f") + "%" if value is not None else "-"


def _table_cells(
    block: Mapping[str, Any], judged: Mapping[str, Any] | None
) -> list[str]:
    """The 12 metric/coverage cells for one group, in contract order."""
    cells = [
        str(block["questions"]),
        _rate_cell(block["filing_hit"]),
        _rate_cell(block["any_gold_page_hit"]),
        _rate_cell(block["all_gold_pages_hit"]),
        _console_cell(block["page_mrr"]),
        str(block["page_mrr_ranked"]),
    ]
    for metric in RATE_COLUMNS:
        cells.append(_rate_cell(_rate_value(judged, metric)))
        cells.append(str(_rate_judged(judged, metric)))
    return cells


def _console_cell(value: float | None) -> str:
    """One page_mrr console cell: 4dp, or `-` when nothing ranked."""
    return f"{float(value):.4f}" if value is not None else "-"


# The console's column headers: the summary CSV's columns aliased short (the
# SAME column set in the SAME order — the repo console's established style of
# short per-metric aliases), with the row label pinned first.
_CONSOLE_HEADERS: tuple[str, ...] = (
    "question_type",
    "n",
    "filing",
    "any_pg",
    "all_pg",
    "page_mrr",
    "mrr_r",
    "acc",
    "acc_j",
    "ref",
    "ref_j",
    "inc",
    "inc_j",
)

_WIDTHS: tuple[int, ...] = (20, 3, 8, 8, 8, 9, 6, 6, 6, 6, 6, 6, 6)


def format_summary(summary: Mapping[str, Any]) -> str:
    """The ONE console table over the summary dict, matching the summary CSV's
    column set (ASCII-safe): deterministic rates and the three Answer Verdict
    rates render as percentages with their judged counts beside them; an absent
    rate or a `--judge none` round reads `-`/0 — never a zero masquerading as
    judged, and no second block or combined score."""
    header = (
        f"== eval summary — config={summary['config']} | mode={summary['mode']} "
        f"| top_k={summary['top_k']} | csv rows: {summary['rows']} =="
    )
    columns = " ".join(
        name.rjust(width) for name, width in zip(_CONSOLE_HEADERS, _WIDTHS)
    )
    lines = [header, columns]
    for question_type, block in _groups(summary):
        judged = _judged_group(summary, question_type)
        cells = [question_type.ljust(_WIDTHS[0])]
        cells.extend(
            value.rjust(width)
            for value, width in zip(_table_cells(block, judged), _WIDTHS[1:])
        )
        lines.append(" ".join(cells).rstrip())
    return "\n".join(lines)
