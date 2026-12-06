"""The report artifact: eighteen columns, one joined verdict per ledger row.

The report is the one per-Question file an evaluator reads (spec answer-verdict,
Artifacts > Report CSV). These tests pin the column contract, the
`(financebench_id, mode)` join, ledger order, the `n-a` staging rule, and the
rewrite-in-place rule. All offline: the run-level seam is `rag_core.eval.run_eval`
with the canned-answer fixture and an injected fake judge, no retriever.
"""

import csv
from pathlib import Path
from types import SimpleNamespace

from rag_core import eval as eval_module
from rag_core import judging, reporting
from tests.test_eval import ANSWERS, ScriptedAnswer, make_config, tmp_eval_set

# The spec's Report CSV contract, transcribed from the spec (an independent
# source of truth), not derived from the module under test.
CONTRACT = (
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
    "answer_verdict",
    "numeric_match",
)


def ledger_row(fid, *, mode="dense", **overrides):
    """One deterministic ledger row, carrying the ledger-only `retrieved_docs` trace."""
    row = {
        "financebench_id": fid,
        "mode": mode,
        "config": "testcfg",
        "question": f"Q {fid}?",
        "type": "domain-relevant",
        "gold_doc": "DOC_A",
        "gold_pages": "1",
        "gold_served_pages": "2",
        "retrieved_docs": "DOC_A",
        "retrieved_pages": "DOC_A:2",
        "filing_hit": "true",
        "any_gold_page_hit": "true",
        "all_gold_pages_hit": "true",
        "page_mrr": "1.0000",
        "insufficient": "false",
        "answer": "0.69",
        "gold_answer": "0.69",
        "numeric_match": "true",
    }
    row.update(overrides)
    return row


def judge_row(fid, verdict="correct", *, mode="dense"):
    """One six-column judge-file row (the judge-file contract)."""
    return {
        "financebench_id": fid,
        "mode": mode,
        "config": "testcfg",
        "question": f"Q {fid}?",
        "type": "domain-relevant",
        "answer_verdict": verdict,
    }


def write_csv(path: Path, columns, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_report(path: Path):
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return list(reader.fieldnames or []), list(reader)


# --- the column contract ----------------------------------------------------


def test_report_columns_are_exactly_the_spec_eighteen_in_order():
    assert reporting.REPORT_COLUMNS == CONTRACT
    assert len(reporting.REPORT_COLUMNS) == 18


def test_report_carries_no_retired_metric_or_replay_column():
    for retired in (
        "answer_precision",
        "answer_recall",
        "faithfulness",
        "context_replay",
        "retrieved_docs",
    ):
        assert retired not in reporting.REPORT_COLUMNS
    assert reporting.JUDGED_CELLS == ("answer_verdict",)


# --- the join ---------------------------------------------------------------


def test_join_reads_n_a_until_the_row_has_a_verdict():
    ledger = [ledger_row("fid_001"), ledger_row("fid_002")]
    before = reporting.join_report_rows(ledger, [])
    assert [row["answer_verdict"] for row in before] == ["n-a", "n-a"]

    after = reporting.join_report_rows(ledger, [judge_row("fid_002", "incorrect")])
    assert [row["answer_verdict"] for row in after] == ["n-a", "incorrect"]
    # the ledger's own numeric verdict keeps its cell beside the judged class
    assert [row["numeric_match"] for row in after] == ["true", "true"]
    # a judge-error row (the judge file's own n-a) stays readable as n-a
    errored = reporting.join_report_rows([ledger_row("fid_003")], [judge_row("fid_003", "n-a")])
    assert errored[0]["answer_verdict"] == "n-a"


def test_join_key_is_financebench_id_plus_mode():
    ledger = [
        ledger_row("fid_001", mode="dense"),
        ledger_row("fid_001", mode="hybrid"),
        ledger_row("fid_002", mode="dense"),
    ]
    judge = [
        judge_row("fid_001", "correct", mode="hybrid"),
        judge_row("fid_001", "incorrect", mode="dense"),
        judge_row("fid_002", "refusal", mode="dense"),
        judge_row("fid_offline", "correct", mode="dense"),  # no ledger row: never rendered
    ]
    rows = reporting.join_report_rows(ledger, judge)
    assert [(row["financebench_id"], row["mode"], row["answer_verdict"]) for row in rows] == [
        ("fid_001", "dense", "incorrect"),
        ("fid_001", "hybrid", "correct"),
        ("fid_002", "dense", "refusal"),
    ]


def test_join_keeps_ledger_order_not_judge_file_order():
    ledger = [ledger_row("fid_b"), ledger_row("fid_a"), ledger_row("fid_c")]
    judge = [
        judge_row("fid_c", "correct"),
        judge_row("fid_b", "incorrect"),
        judge_row("fid_a", "refusal"),
    ]
    rows = reporting.join_report_rows(ledger, judge)
    assert [row["financebench_id"] for row in rows] == ["fid_b", "fid_a", "fid_c"]
    assert [row["answer_verdict"] for row in rows] == ["incorrect", "refusal", "correct"]


# --- the written file -------------------------------------------------------


def test_write_report_renders_n_a_without_a_judge_file(tmp_path):
    results_dir = tmp_path / "results" / "eval"
    write_csv(results_dir / "testcfg_dense.csv", eval_module.CSV_COLUMNS, [ledger_row("fid_001")])

    path = reporting.write_report(results_dir, "testcfg", "dense")
    header, rows = read_report(path)
    assert header == list(CONTRACT)  # the header IS the contract
    assert len(rows) == 1
    assert rows[0]["answer_verdict"] == "n-a"  # a --judge none round: no error
    assert "retrieved_docs" not in header  # the ledger trace is dropped


def test_a_ledger_row_without_a_judge_row_is_n_a_with_no_error(tmp_path):
    results_dir = tmp_path / "results" / "eval"
    write_csv(
        results_dir / "testcfg_dense.csv",
        eval_module.CSV_COLUMNS,
        [ledger_row("fid_001"), ledger_row("fid_002")],
    )
    write_csv(
        results_dir / "testcfg_dense_judge.csv", judging.JUDGE_COLUMNS,
        [judge_row("fid_002", "correct")],
    )

    path = reporting.write_report(results_dir, "testcfg", "dense")
    _, rows = read_report(path)
    assert [row["financebench_id"] for row in rows] == ["fid_001", "fid_002"]
    assert [row["answer_verdict"] for row in rows] == ["n-a", "correct"]


def test_write_report_rewrites_in_place_when_the_verdict_arrives(tmp_path):
    results_dir = tmp_path / "results" / "eval"
    write_csv(
        results_dir / "testcfg_dense.csv",
        eval_module.CSV_COLUMNS,
        [ledger_row("fid_001"), ledger_row("fid_002")],
    )
    path = reporting.write_report(results_dir, "testcfg", "dense")
    _, before = read_report(path)
    assert [row["answer_verdict"] for row in before] == ["n-a", "n-a"]

    write_csv(
        results_dir / "testcfg_dense_judge.csv", judging.JUDGE_COLUMNS,
        [judge_row("fid_002", "correct")],
    )
    path = reporting.write_report(results_dir, "testcfg", "dense")
    header, after = read_report(path)
    assert header == list(CONTRACT)
    assert len(after) == 2  # rewritten, never appended (an append would carry 4 rows)
    assert [row["answer_verdict"] for row in after] == ["n-a", "correct"]
    assert path.read_text(encoding="utf-8").count("financebench_id") == 1  # one header


# --- the run seam -----------------------------------------------------------


class VerdictJudge:
    """The injected judge engine: one scripted verdict per row, reason discarded."""

    model = "fake-judge"

    def __init__(self):
        self.calls = 0
        self.retries = 0

    async def verdict(self, *, question, reference, response):
        self.calls += 1
        return SimpleNamespace(value="correct", reason="RATIONALE-not-persisted")


def test_run_eval_writes_the_report_with_the_joined_verdict(tmp_path):
    results_dir = tmp_path / "results" / "eval"
    outcome = eval_module.run_eval(
        make_config(),
        modes=("dense",),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        judge="both",
        judge_factory=lambda config: VerdictJudge(),
    )

    report = Path(outcome["runs"][0]["report"])
    header, rows = read_report(report)
    assert header == list(CONTRACT)
    assert [row["financebench_id"] for row in rows] == ["fid_001", "fid_002", "fid_003"]
    assert [row["answer_verdict"] for row in rows] == ["correct", "correct", "correct"]
    assert [row["numeric_match"] for row in rows] == ["true", "true", "n-a"]
    assert "RATIONALE" not in report.read_text(encoding="utf-8")
