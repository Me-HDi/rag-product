"""The summary surfaces (ticket 05): the human summary CSV, the ONE console table,
and the judged block's aggregation.

Pure renderer tests on hand-built summary dicts — the exact dict shapes the
runner's passes write (the deterministic block + the Answer Verdict `judge`
block when a judged pass ran). Cell values are hand-computed literals, so a
renderer cannot pass by recomputing itself. The seam-level tests live with the
runner (tests/test_eval.py) and the judged pass (tests/test_judging.py); here
the renderer's and aggregator's own shapes are the seam.
"""

import csv
import json

import pytest

from rag_core import eval_summary


def verdict_group(*, correct: int, incorrect: int, refusal: int, na: int) -> dict:
    """One `judge` group entry with hand-computed values (literal shape check)."""
    judged = correct + incorrect + refusal

    def rate(count: int) -> float | None:
        return count / judged if judged else None

    return {
        "answer_verdict": {
            "correct": correct,
            "incorrect": incorrect,
            "refusal": refusal,
            "na": na,
        },
        "accuracy": {"rate": rate(correct), "judged": judged, "na": na},
        "refusal_rate": {"rate": rate(refusal), "judged": judged, "na": na},
        "incorrect_rate": {"rate": rate(incorrect), "judged": judged, "na": na},
    }


def judged_round_summary() -> dict:
    """The ONE summary dict mid-judgment: deterministic block plus the Answer
    Verdict `judge` block — two types judged, the third not yet (a partial
    pass), so the renderer must absent-mark the unjudged group."""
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
            "by_question_type": {
                "domain-relevant": verdict_group(
                    correct=1, incorrect=0, refusal=0, na=0
                ),
                "metrics-generated": verdict_group(
                    correct=0, incorrect=0, refusal=1, na=0
                ),
            },
            "overall": verdict_group(correct=1, incorrect=0, refusal=1, na=1),
        },
    }


def none_round_summary() -> dict:
    """The `--judge none` shape: a deterministic-only round rewrites the summary
    WITHOUT a `judge` key — the judged columns must read absent, never zero."""
    summary = judged_round_summary()
    del summary["judge"]
    return summary


def write(tmp_path, summary) -> list[dict]:
    """write_summary_csv through the path helper, then read the rows back."""
    path = eval_summary.summary_csv_path(tmp_path, "testcfg", "dense")
    eval_summary.write_summary_csv(path, summary)
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_verdict_vocabulary_metric_name_and_judged_tuple_have_one_owner():
    """The three verdicts in glossary order, the one judged metric's name, and
    the one-metric tuple live in `eval_summary` (spec: one owner per shape)."""
    assert eval_summary.VERDICTS == ("correct", "incorrect", "refusal")
    assert eval_summary.ANSWER_VERDICT_METRIC == "answer_verdict"
    assert eval_summary.JUDGED_METRICS == (eval_summary.ANSWER_VERDICT_METRIC,)


def test_summary_columns_are_the_ticket_contract_exactly():
    """The summary CSV's exact, ordered columns: the deterministic block, then
    each of the three rates followed by its judged denominator."""
    assert eval_summary.SUMMARY_COLUMNS == (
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


def test_write_summary_csv_renders_one_row_per_type_plus_overall(tmp_path):
    """Judged round: a row per Question type (sorted) + `overall` last; every
    rate at 4dp followed by its judged denominator; the unjudged group reads
    n-a / 0."""
    rows = write(tmp_path, judged_round_summary())

    assert [row["question_type"] for row in rows] == [
        "domain-relevant",
        "metrics-generated",
        "novel-generated",
        "overall",
    ]
    assert list(rows[0]) == list(eval_summary.SUMMARY_COLUMNS)  # exact order

    overall = rows[-1]
    assert overall["n"] == "3"
    assert overall["filing"] == "1.0000"
    assert overall["any_pg"] == "0.6667"  # 2 of 3 rows hit a mapped gold page
    assert overall["all_pg"] == "0.3333"  # 1 of 3
    assert overall["page_mrr"] == "0.7500"  # mean of the two ranked rows
    assert overall["page_mrr_ranked"] == "2"
    assert overall["accuracy"] == "0.5000"  # 1 correct / 2 judged
    assert overall["accuracy_judged"] == "2"
    assert overall["refusal_rate"] == "0.5000"  # 1 refusal / 2 judged
    assert overall["refusal_rate_judged"] == "2"
    assert overall["incorrect_rate"] == "0.0000"  # 0 incorrect / 2 judged
    assert overall["incorrect_rate_judged"] == "2"

    corrected = rows[0]  # domain-relevant: its one row was judged correct
    assert corrected["n"] == "1"
    assert corrected["accuracy"] == "1.0000" and corrected["accuracy_judged"] == "1"
    assert corrected["refusal_rate"] == "0.0000"
    assert corrected["refusal_rate_judged"] == "1"
    assert corrected["incorrect_rate"] == "0.0000"
    assert corrected["incorrect_rate_judged"] == "1"

    refused = rows[1]  # metrics-generated: its one row was judged a refusal
    assert refused["accuracy"] == "0.0000" and refused["accuracy_judged"] == "1"
    assert refused["refusal_rate"] == "1.0000"
    assert refused["refusal_rate_judged"] == "1"

    unjudged = rows[2]  # novel-generated: no verdict yet for it
    assert unjudged["n"] == "1"
    assert unjudged["page_mrr"] == "n-a" and unjudged["page_mrr_ranked"] == "0"
    for metric in ("accuracy", "refusal_rate", "incorrect_rate"):
        assert unjudged[metric] == "n-a"  # absent rate, never a zero
        assert unjudged[f"{metric}_judged"] == "0"  # no fake denominator


def test_write_summary_csv_marks_judged_columns_absent_on_a_none_round(tmp_path):
    """--judge none (no `judge` block): every rate reads n-a and its denominator
    reads 0 — absent-but-marked, NEVER a zero rate."""
    rows = write(tmp_path, none_round_summary())

    assert len(rows) == 4
    for row in rows:
        assert row["n"] == "1" or row["question_type"] == "overall"
        for metric in ("accuracy", "refusal_rate", "incorrect_rate"):
            assert row[metric] == "n-a"
            assert row[f"{metric}_judged"] == "0"
    # deterministic columns behave exactly as before the verdict block
    overall = rows[-1]
    assert overall["n"] == "3" and overall["filing"] == "1.0000"
    assert overall["page_mrr"] == "0.7500" and overall["page_mrr_ranked"] == "2"


def test_write_summary_csv_is_a_derived_surface_rewritten_fresh(tmp_path):
    """The summary CSV is DERIVED (rewritten each round, never appended):
    a second write with a different dict replaces the first entirely."""
    write(tmp_path, none_round_summary())
    rows = write(tmp_path, judged_round_summary())
    assert len(rows) == 4
    assert rows[-1]["accuracy"] == "0.5000"  # the judged state now renders


# --- the judged block: verdict counts, denominators, na -----------------------


def ledger_row(fid: str, question_type: str, *, mode: str = "dense") -> dict:
    return {"financebench_id": fid, "mode": mode, "type": question_type}


def judge_row(fid: str, verdict: str, *, mode: str = "dense") -> dict:
    return {"financebench_id": fid, "mode": mode, "answer_verdict": verdict}


def test_judge_block_carries_verdict_counts_and_three_rates_per_group():
    """The canonical JSON's `judge` block: the three verdict counts, the n-a
    count, and each rate's judged/na counts — per Question type and overall."""
    rows = [
        ledger_row("f1", "domain-relevant"),
        ledger_row("f2", "domain-relevant"),
        ledger_row("f3", "metrics-generated"),
        ledger_row("f4", "metrics-generated"),
        ledger_row("f5", "novel-generated"),
    ]
    judge_rows = [
        judge_row("f1", "correct"),
        judge_row("f2", "incorrect"),
        judge_row("f3", "refusal"),
        judge_row("f4", "n-a"),
    ]

    block = eval_summary.judge_block(rows, judge_rows)

    assert block["by_question_type"]["domain-relevant"] == {
        "answer_verdict": {"correct": 1, "incorrect": 1, "refusal": 0, "na": 0},
        "accuracy": {"rate": 0.5, "judged": 2, "na": 0},
        "refusal_rate": {"rate": 0.0, "judged": 2, "na": 0},
        "incorrect_rate": {"rate": 0.5, "judged": 2, "na": 0},
    }
    assert block["by_question_type"]["metrics-generated"]["answer_verdict"] == {
        "correct": 0,
        "incorrect": 0,
        "refusal": 1,
        "na": 1,
    }
    assert block["by_question_type"]["metrics-generated"]["accuracy"] == {
        "rate": 0.0,
        "judged": 1,
        "na": 1,
    }
    assert block["overall"] == {
        "answer_verdict": {"correct": 1, "incorrect": 1, "refusal": 1, "na": 2},
        "accuracy": {"rate": 1 / 3, "judged": 3, "na": 2},
        "refusal_rate": {"rate": 1 / 3, "judged": 3, "na": 2},
        "incorrect_rate": {"rate": 1 / 3, "judged": 3, "na": 2},
    }


def test_judge_block_rates_share_one_denominator_and_sum_to_one():
    rows = [ledger_row(f"f{index}", "domain-relevant") for index in range(5)]
    judge_rows = [
        judge_row("f0", "correct"),
        judge_row("f1", "incorrect"),
        judge_row("f2", "refusal"),
        judge_row("f3", "correct"),
        judge_row("f4", "n-a"),
    ]

    overall = eval_summary.judge_block(rows, judge_rows)["overall"]
    judged = overall["answer_verdict"]["correct"] + (
        overall["answer_verdict"]["incorrect"] + overall["answer_verdict"]["refusal"]
    )
    assert overall["answer_verdict"]["na"] == 1
    assert overall["accuracy"]["judged"] == judged == 4
    assert overall["refusal_rate"]["judged"] == judged
    assert overall["incorrect_rate"]["judged"] == judged
    assert (
        overall["accuracy"]["rate"]
        + overall["refusal_rate"]["rate"]
        + overall["incorrect_rate"]["rate"]
    ) == pytest.approx(1.0)


def test_judge_block_every_rate_is_null_and_na_counts_the_group_when_unjudged():
    """judged == 0: the three rates are null (not zero) and every non-verdict
    row counts in `na`."""
    block = eval_summary.judge_block(
        [ledger_row("f1", "novel-generated")], []
    )["overall"]

    assert block["answer_verdict"] == {
        "correct": 0,
        "incorrect": 0,
        "refusal": 0,
        "na": 1,
    }
    for metric in ("accuracy", "refusal_rate", "incorrect_rate"):
        assert block[metric] == {"rate": None, "judged": 0, "na": 1}


def test_judge_block_joins_on_id_and_mode_and_ignores_stray_judge_rows():
    """Only a ledger row's own (financebench_id, mode) verdict counts; a judge
    row for another mode or an offline id is not invented into the group."""
    rows = [ledger_row("f1", "domain-relevant")]
    judge_rows = [
        judge_row("f1", "correct", mode="hybrid"),  # wrong mode: no verdict here
        judge_row("f_offline", "refusal"),  # absent from the ledger: ignored
    ]
    overall = eval_summary.judge_block(rows, judge_rows)["overall"]
    assert overall["answer_verdict"] == {
        "correct": 0,
        "incorrect": 0,
        "refusal": 0,
        "na": 1,
    }
    assert overall["accuracy"] == {"rate": None, "judged": 0, "na": 1}


def test_no_retired_metric_name_or_combined_score_on_any_surface(tmp_path):
    """The judged block replaces the claim-level names everywhere; no surface
    prints a single combined score."""
    summary = judged_round_summary()
    rows = write(tmp_path, summary)
    surfaces = (
        json.dumps(summary),
        json.dumps(rows),
        eval_summary.format_summary(summary),
        " ".join(eval_summary.SUMMARY_COLUMNS),
    )
    for text in surfaces:
        for retired in (
            "answer_precision",
            "answer_recall",
            "faithfulness",
            "context_replay",
        ):
            assert retired not in text
        assert "combined" not in text
        assert "score" not in text.lower()


# --- the ONE console table ------------------------------------------------------

# The console's column aliases (independent map in the test): the SAME column
# set as the summary CSV, rendered ASCII-short the way the repo's console
# already aliases (page_mrr_ranked -> mrr_r).
CONSOLE_ALIASES = {
    "n": "n",
    "filing": "filing",
    "any_pg": "any_pg",
    "all_pg": "all_pg",
    "page_mrr": "page_mrr",
    "page_mrr_ranked": "mrr_r",
    "accuracy": "acc",
    "accuracy_judged": "acc_j",
    "refusal_rate": "ref",
    "refusal_rate_judged": "ref_j",
    "incorrect_rate": "inc",
    "incorrect_rate_judged": "inc_j",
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


def test_format_summary_is_one_table_with_no_second_block():
    text = eval_summary.format_summary(judged_round_summary())
    assert text.count("== eval summary") == 1
    assert "== judge" not in text  # the old judged side block is dead


def test_format_summary_renders_the_three_rates_with_their_denominators():
    """Judged round: one row per type + overall; each rate as a percentage
    followed by its judged count; the unjudged group reads `-`/0."""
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
    assert overall["acc"] == "50.0%" and overall["acc_j"] == "2"
    assert overall["ref"] == "50.0%" and overall["ref_j"] == "2"
    assert overall["inc"] == "0.0%" and overall["inc_j"] == "2"

    refused = dict(zip(header, body[1]))
    assert refused["acc"] == "0.0%" and refused["acc_j"] == "1"
    assert refused["ref"] == "100.0%" and refused["ref_j"] == "1"

    unjudged = dict(zip(header, body[2]))
    assert unjudged["page_mrr"] == "-" and unjudged["mrr_r"] == "0"
    for column in ("acc", "ref", "inc"):
        assert unjudged[column] == "-"  # absent, never a zero rate
    for column in ("acc_j", "ref_j", "inc_j"):
        assert unjudged[column] == "0"


def test_format_summary_marks_judged_columns_absent_never_zero_on_none_round():
    """--judge none: every judged rate reads `-` and its denominator reads 0 —
    absent-but-marked, never rendered as zero rates."""
    header, body = console_rows(none_round_summary())

    for row in body:
        cells = dict(zip(header, row))
        for column in ("acc", "ref", "inc"):
            assert cells[column] == "-"
        for column in ("acc_j", "ref_j", "inc_j"):
            assert cells[column] == "0"
    overall = dict(zip(header, body[-1]))
    assert overall["page_mrr"] == "0.7500" and overall["mrr_r"] == "2"
