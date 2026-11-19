"""The summary surfaces (ticket 04): the human summary CSV, the ONE console table.

Pure renderer tests on hand-built summary dicts — the exact dict shapes the
runner's passes write (the deterministic block + the judged block merged under
`judge` when a judged pass ran). Cell values are hand-computed literals, so a
renderer cannot pass by recomputing itself. The seam-level tests live with the
runner (tests/test_eval.py) and the judged pass (tests/test_judging.py); here
the renderer's own shapes are the seam.
"""

import csv

from rag_core import eval_summary


def judged_round_summary() -> dict:
    """The ONE summary dict mid-judgment: deterministic block plus the judged
    block under `judge` — judged so far: the domain-relevant row only (the
    other two types are judged-later groups the renderer must absent-mark)."""
    return {
        "config": "testcfg",
        "mode": "dense",
        "top_k": 3,
        "rows": 3,
        "by_question_type": {
            "domain-relevant": {
                "questions": 1,
                "filing_hit": 1.0,
                "any_gold_page_hit": 1.0,
                "all_gold_pages_hit": 1.0,
                "page_mrr": 0.5,
                "page_mrr_ranked": 1,
                "numeric_match": 1.0,
                "numeric_applicable": 1,
                "numeric_na": 0,
            },
            "metrics-generated": {
                "questions": 1,
                "filing_hit": 1.0,
                "any_gold_page_hit": 1.0,
                "all_gold_pages_hit": 0.0,
                "page_mrr": 1.0,
                "page_mrr_ranked": 1,
                "numeric_match": 1.0,
                "numeric_applicable": 1,
                "numeric_na": 0,
            },
            "novel-generated": {
                "questions": 1,
                "filing_hit": 1.0,
                "any_gold_page_hit": 0.0,
                "all_gold_pages_hit": 0.0,
                "page_mrr": None,
                "page_mrr_ranked": 0,
                "numeric_match": None,
                "numeric_applicable": 0,
                "numeric_na": 1,
            },
        },
        "overall": {
            "questions": 3,
            "filing_hit": 1.0,
            "any_gold_page_hit": 2 / 3,
            "all_gold_pages_hit": 1 / 3,
            "page_mrr": 0.75,
            "page_mrr_ranked": 2,
            "numeric_match": 1.0,
            "numeric_applicable": 2,
            "numeric_na": 1,
        },
        "judge": {
            "rows": 1,
            "by_question_type": {
                "domain-relevant": {
                    "faithfulness": {"mean": 0.8, "ranked": 1, "na": 0},
                    "answer_precision": {"mean": 0.4, "ranked": 1, "na": 0},
                    "answer_recall": {"mean": 1.0, "ranked": 1, "na": 0},
                    "context_replay": {"exact": 1, "set": 0, "drift": 0},
                },
            },
            "overall": {
                "faithfulness": {"mean": 0.8, "ranked": 1, "na": 0},
                "answer_precision": {"mean": 0.4, "ranked": 1, "na": 0},
                "answer_recall": {"mean": 1.0, "ranked": 1, "na": 0},
                "context_replay": {"exact": 1, "set": 0, "drift": 0},
            },
        },
    }


def none_round_summary() -> dict:
    """The NONE-round shape (ticket 02: a deterministic-only round rewrites the
    summary WITHOUT a `judge` key): same deterministic block, judged absent."""
    summary = judged_round_summary()
    del summary["judge"]
    return summary


def write(tmp_path, summary) -> list[dict]:
    """write_summary_csv through the path helper, then the read back rows."""
    path = eval_summary.summary_csv_path(tmp_path, "testcfg", "dense")
    eval_summary.write_summary_csv(path, summary)
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_verdict_vocabulary_and_metric_name_have_one_owner():
    """The three verdicts in glossary order and the judged metric's name live
    beside `JUDGED_METRICS`; the prompt, the judge file, the report, and both
    summary renderers import them instead of restating a literal."""
    assert eval_summary.VERDICTS == ("correct", "incorrect", "refusal")
    assert eval_summary.ANSWER_VERDICT_METRIC == "answer_verdict"


def test_summary_columns_follow_the_contract_order():
    """The ticket's column contract, exact and ordered: one determinstic metric
    family (n everywhere, filing/any_pg/all_pg Rates covered by n), then each
    mean whose coverage IS a count (page_mrr + the three judged) followed by
    its paired `*_ranked` coverage column."""
    assert eval_summary.SUMMARY_COLUMNS == (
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


def test_write_summary_csv_renders_one_row_per_type_plus_overall(tmp_path):
    """Judged round: a row per Question type (sorted) + `overall` last; every
    metric mean to 4dp with its paired coverage count beside; judged cells run
    over finite judged cells only — the judged-so-far type full, the others
    absent-marked."""
    rows = write(tmp_path, judged_round_summary())

    assert [row["question_type"] for row in rows] == [
        "domain-relevant",
        "metrics-generated",
        "novel-generated",
        "overall",
    ]
    overall = rows[-1]
    assert overall["n"] == "3"
    assert overall["filing"] == "1.0000"
    assert overall["any_pg"] == "0.6667"  # 2 of 3 rows hit a mapped gold page
    assert overall["all_pg"] == "0.3333"  # 1 of 3
    assert overall["page_mrr"] == "0.7500"  # mean of the two ranked rows
    assert overall["page_mrr_ranked"] == "2"
    assert overall["answer_precision"] == "0.4000"
    assert overall["answer_precision_ranked"] == "1"
    assert overall["answer_recall"] == "1.0000"
    assert overall["answer_recall_ranked"] == "1"
    assert overall["faithfulness"] == "0.8000"
    assert overall["faithfulness_ranked"] == "1"

    judged_type = rows[0]
    assert judged_type["n"] == "1"
    assert judged_type["page_mrr"] == "0.5000" and judged_type["page_mrr_ranked"] == "1"
    assert (
        judged_type["answer_precision"] == "0.4000"
        and judged_type["answer_precision_ranked"] == "1"
    )

    unjudged_type = rows[2]  # novel-generated: no judged rows yet for it
    assert unjudged_type["page_mrr"] == "n-a" and unjudged_type["page_mrr_ranked"] == "0"
    assert unjudged_type["answer_precision"] == "n-a"
    assert unjudged_type["answer_precision_ranked"] == "0"


def test_write_summary_csv_marks_judged_columns_absent_on_a_none_round(tmp_path):
    """--judge none (no `judge` block on the dict): the judged means read n-a
    and their coverage counts read 0 — absent-but-marked, NEVER zeroes."""
    rows = write(tmp_path, none_round_summary())

    assert len(rows) == 4
    for row in rows:
        for metric in ("answer_precision", "answer_recall", "faithfulness"):
            assert row[metric] == "n-a"
            assert row[f"{metric}_ranked"] == "0"
    # deterministic columns behave exactly as today
    overall = rows[-1]
    assert overall["n"] == "3" and overall["filing"] == "1.0000"
    assert overall["page_mrr"] == "0.7500" and overall["page_mrr_ranked"] == "2"


def test_write_summary_csv_is_a_derived_surface_rewritten_fresh(tmp_path):
    """The summary CSV is DERIVED (rewritten each round, never appended):
    a second write with a different dict replaces the first entirely."""
    write(tmp_path, none_round_summary())
    rows = write(tmp_path, judged_round_summary())
    assert len(rows) == 4
    overall = rows[-1]
    assert overall["answer_precision"] == "0.4000"  # the judged state now renders


# --- the ONE console table ------------------------------------------------------

# The console's column aliases (independent map in the test): the SAME column
# set as the summary CSV, rendered ASCII-short the way the repo's console
# already aliases (numeric_match → numeric in the pre-retool table).
CONSOLE_ALIASES = {
    "n": "n",
    "filing": "filing",
    "any_pg": "any_pg",
    "all_pg": "all_pg",
    "page_mrr": "page_mrr",
    "page_mrr_ranked": "mrr_r",
    "answer_precision": "prec",
    "answer_precision_ranked": "prec_r",
    "answer_recall": "recall",
    "answer_recall_ranked": "recall_r",
    "faithfulness": "faith",
    "faithfulness_ranked": "faith_r",
}


def console_rows(summary) -> tuple[list[str], list[list[str]]]:
    """format_summary's header tokens and one token list per data row."""
    from rag_core import eval as eval_module

    text = eval_module.format_summary(summary)
    lines = text.splitlines()
    header = lines[1].split()
    return header, [lines[index].split() for index in range(2, len(lines))]


def test_format_summary_header_carries_the_csv_column_set_in_order():
    """The console table's columns ARE the summary CSV's columns (aliased
    short, same order): every CSV column maps 1:1 onto a console column."""
    header, _ = console_rows(none_round_summary())
    expected = ["question_type"] + [
        CONSOLE_ALIASES[column] for column in eval_summary.SUMMARY_COLUMNS[1:]
    ]
    assert header == expected


def test_format_summary_renders_judged_round_values_without_a_side_block():
    """Judged round: one row per type + overall, judged means rendered beside
    their coverage counts (the judged console lines are GONE as a block)."""
    header, body = console_rows(judged_round_summary())

    assert [row[0] for row in body] == [
        "domain-relevant",
        "metrics-generated",
        "novel-generated",
        "overall",
    ]
    assert all(len(row) == len(header) for row in body)

    overall = dict(zip(header, body[-1]))
    assert overall["n"] == "3"
    assert overall["filing"] == "100.0%" and overall["any_pg"] == "66.7%"
    assert overall["all_pg"] == "33.3%"
    assert overall["page_mrr"] == "0.7500" and overall["mrr_r"] == "2"
    assert overall["prec"] == "40.0%" and overall["prec_r"] == "1"
    assert overall["recall"] == "100.0%" and overall["recall_r"] == "1"
    assert overall["faith"] == "80.0%" and overall["faith_r"] == "1"

    judged = dict(zip(header, body[0]))
    assert judged["page_mrr"] == "0.5000" and judged["mrr_r"] == "1"
    assert judged["faith"] == "80.0%" and judged["faith_r"] == "1"

    unjudged = dict(zip(header, body[2]))
    assert unjudged["page_mrr"] == "-" and unjudged["mrr_r"] == "0"
    assert unjudged["prec"] == "-" and unjudged["prec_r"] == "0"


def test_format_summary_marks_judged_columns_absent_never_zero_on_none_round():
    """--judge none: judged means read `-` and their counts read 0 — the judged
    columns are absent-but-marked, never rendered as zero rates."""
    header, body = console_rows(none_round_summary())

    for row in body:
        cells = dict(zip(header, row))
        for column in ("prec", "recall", "faith"):
            assert cells[column] == "-"
        for column in ("prec_r", "recall_r", "faith_r"):
            assert cells[column] == "0"  # nothing judged; deterministic counts keep their values
    overall = dict(zip(header, body[-1]))
    assert overall["page_mrr"] == "0.7500" and overall["mrr_r"] == "2"
