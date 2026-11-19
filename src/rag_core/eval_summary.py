"""The eval summary surfaces (ticket 04): ONE summary dict, rendered three ways.

`rag_core.eval.summarize` aggregates a (config, mode) ledger into the ONE
summary dict — deterministic metrics per Question type plus overall. When a
judged pass ran, `rag_core.judging.merge_with_summary` folds the judged block
under the dict's `judge` key (per type + overall, `mean`/`ranked`/`na` per
metric; a `--judge none` round rewrites the dict WITHOUT that key — the
renderers here tolerate both shapes). This module renders that dict:

- the canonical summary JSON is the dict itself, written verbatim by the pass
  that last owned it (the deterministic-only pass or the judged pass);
- the HUMAN summary CSV `<config>_<mode>_summary.csv` — a row per Question
  type plus `overall`, metric means at 4dp with their paired coverage counts;
- the ONE console table (`format_summary`) — the same column set as the CSV,
  so a staged window's reading needs no separate judged side block.

The CSV is a DERIVED artifact: rewritten fresh every round, never appended and
never the source of truth (the ledger and the judge sidecar stay sources; the
JSON stays canonical). Metric cells render at 4dp like every other metric cell
in the repo's CSV artifacts; an absent mean renders `n-a` — a `--judge none`
round reads n-a in the judged columns and 0 in their count columns, never a
zero mean, so an unjudged cell cannot masquerade as a judged zero.

Column contract: `question_type` labels the row (the deterministic rates'
coverage IS `n`, sitting beside them); every mean whose coverage is a count
(`page_mrr` and the three judged metrics) is followed by its paired
`*_ranked` count column, exactly as the ticket speccs. Judged coverage counts
are the finite-verdict counts (`ranked`); the full `ranked`/`na` counts,
`numeric_na`, and the replay-class ledger stay canonical in the JSON block.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

NA = "n-a"  # an absent mean cell (the repo's universal not-applicable mark)

# The summary CSV column contract, exact and ordered: the row label first, then
# the deterministic block (n beside the rate columns; page_mrr + its covered
# ranked count), then the three judged means each with its `*_ranked` count.
SUMMARY_COLUMNS: tuple[str, ...] = (
    "question_type",
    "n",
    "filing",
    "any_pg",
    "all_pg",
    "page_mrr",
    "page_mrr_ranked",
    "answer_precision",
    "answer_precision_ranked",
    "answer_recall",
    "answer_recall_ranked",
    "faithfulness",
    "faithfulness_ranked",
)

# The canonical judged metric vocabulary, answer-first: the order the summary
# surfaces (CSV columns, console, JSON) carry. One owner (see CODING_STANDARDS.md,
# "One owner per shape") — importers must not restate it.
JUDGED_METRICS = ("answer_precision", "answer_recall", "faithfulness")

# The Answer Verdict vocabulary (GLOSSARY.md): the three verdicts in glossary
# order and the one judged metric's name, owned beside JUDGED_METRICS. Every
# consumer — the prompt, the judged pass, the judge file, the report, and both
# summary renderers — imports these and never restates a literal. JUDGED_METRICS
# becomes `(ANSWER_VERDICT_METRIC,)` when the artifact cells swap; until then it
# keeps its value, so no metric name or artifact shape moves.
VERDICTS = ("correct", "incorrect", "refusal")
ANSWER_VERDICT_METRIC = "answer_verdict"


def summary_csv_path(results_dir: Path | str, config_name: str, mode: str) -> Path:
    """The per-(config, mode) human summary CSV rendered from the summary dict."""
    return Path(results_dir) / f"{config_name}_{mode}_summary.csv"


def _judged_group(summary: Mapping[str, Any], question_type: str) -> Mapping[str, Any] | None:
    """The judged block's group for one question_type (`overall` included), or
    None when no judged pass has touched this round yet."""
    judge = summary.get("judge") or {}
    if question_type == "overall":
        return judge.get("overall") or None
    return (judge.get("by_question_type") or {}).get(question_type) or None


def _judged_mean(group: Mapping[str, Any] | None, metric: str) -> float | None:
    """The judged mean for one metric of one group (None when absent or the
    group carries no finite value)."""
    if group is None:
        return None
    return (group.get(metric) or {}).get("mean")


def _judged_ranked(group: Mapping[str, Any] | None, metric: str) -> int:
    """The judged coverage count for one metric (0 when nothing was judged)."""
    if group is None:
        return 0
    return int((group.get(metric) or {}).get("ranked") or 0)


def _mean_cell(value: Any) -> str:
    """One 0..1 mean cell: 4 decimal places, or the absent mark."""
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
    for metric in JUDGED_METRICS:
        row[metric] = _mean_cell(_judged_mean(judged, metric))
        row[f"{metric}_ranked"] = str(_judged_ranked(judged, metric))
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


def _rate_cell(value: float | None) -> str:
    """One rate cell for the console: a percentage, or `-` when absent."""
    return format(value * 100, ".1f") + "%" if value is not None else "-"


def _table_cells(block: Mapping[str, Any], judged: Mapping[str, Any] | None) -> list[str]:
    """The 12 metric/coverage cells for one group, in contract order."""
    cells = [
        str(block["questions"]),
        _rate_cell(block["filing_hit"]),
        _rate_cell(block["any_gold_page_hit"]),
        _rate_cell(block["all_gold_pages_hit"]),
        _console_cell(block["page_mrr"]),
        str(block["page_mrr_ranked"]),
    ]
    for metric in JUDGED_METRICS:
        cells.append(_rate_cell(_judged_mean(judged, metric)))
        cells.append(str(_judged_ranked(judged, metric)))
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
    "prec",
    "prec_r",
    "recall",
    "recall_r",
    "faith",
    "faith_r",
)

_WIDTHS: tuple[int, ...] = (20, 3, 8, 8, 8, 9, 6, 7, 6, 7, 8, 7, 7)


def format_summary(summary: Mapping[str, Any]) -> str:
    """The ONE console table over the summary dict, matching the summary CSV's
    column set (ASCII-safe): deterministic rates and judged means render as
    percentages with their coverage counts beside them; an absent rate or a
    `--judge none` round reads `-`/0 — never a zero masquerading as judged."""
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
