"""The deterministic eval contract: numeric match, row scorer, CSV, resumable runner.

All seams are pure functions or injected fakes — no network, no Qdrant, no LLM
(spec Testing Decisions). The runner seam is `rag_core.eval.run_eval` called
with a fake `answer` callable (scripts `Answer`s or raises the TransportErrors
the ADR-0002 policy raises), a fake config mapping, and a tmp eval-set file:
the same seam `python -m apps.eval run` wires argv into.
"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_core import eval as eval_module
from rag_core import prompts
from rag_core.config import Config
from rag_core.embeddings import TransportError
from rag_core.pipeline import Answer

GOLD_MULTI = (
    "No, the company is managing CAPEX efficiently, evident from: "
    "CAPEX/Revenue Ratio: 5.1% Fixed assets/Total Assets: 20% Return on Assets= 12.4%"
)


def make_config(**overrides) -> Config:
    """A Config carrying the keys the runner consumes (offset/tolerance included)."""
    data = {
        "serving": {"llm": {"model": "fake-chat"}},
        "embeddings": {"model": "fake-embed"},
        "retrieval": {"top_k": 3},
        "gold_page_offset": 1,
        "numeric_tolerance": 0.01,
    }
    data.update(overrides)
    return Config(data, name="testcfg")


# --- numeric match ----------------------------------------------------------


def test_percent_tolerance_boundary_is_inclusive():
    """|answer − gold| <= tolerance × |gold| — ON the boundary is a match."""
    assert eval_module.numeric_match("11.0", "10", 0.1) is True  # exactly 10%: inclusive
    assert eval_module.numeric_match("11.000001", "10", 0.1) is False


def test_relative_tolerance_is_relative_to_gold():
    assert eval_module.numeric_match("1010", "1000", 0.01) is True  # exactly 1% off
    assert eval_module.numeric_match("10", "10000", 0.01) is False  # same abs gap: not 1%
    assert eval_module.numeric_match("10010", "10000", 0.01) is True


def test_extraction_normalizes_separators_currency_and_percent():
    assert eval_module.numeric_match("$1,234.56", "1234.56", 0.01) is True
    assert eval_module.numeric_match("5.1 percent", "5.1%", 0.01) is True
    assert eval_module.numeric_match("$ 0.55", "0.55", 0.01) is True
    assert eval_module.numeric_match("1,024", "1024", 0.01) is True


def test_scale_suffixes_and_words_multiply_the_face_value():
    assert eval_module.numeric_match("$1.5 billion", "1500000000", 0.01) is True
    assert eval_module.numeric_match("2.77M", "2,770,000", 0.01) is True
    assert eval_module.numeric_match("$32,502 million", "$32.5B", 0.01) is True
    assert eval_module.numeric_match("$229 million", "$0.229B", 0.01) is True
    assert eval_module.numeric_match("1.5B and 2T", "1500000000 and 2 trillion", 0.01) is True


def test_percent_plain_cross_normalization_only_through_the_flag():
    assert eval_module.numeric_match("0.051", "5.1%", 0.01) is True  # 0.051 ≡ 5.1%
    assert eval_module.numeric_match("5.1%", "0.051", 0.01) is True
    assert eval_module.numeric_match("5.1", "5.1%", 0.01) is False  # unit claim is wrong
    assert eval_module.numeric_match("5.1%", "5.1%", 0.01) is True


def test_rounded_variants_pass_within_tolerance():
    assert eval_module.numeric_match("2.77", "2.774729", 0.01) is True  # 0.17% off
    assert eval_module.numeric_match("10.2", "10.18", 0.01) is True
    assert eval_module.numeric_match("10.5", "10.18", 0.01) is False


def test_zero_gold_matches_only_zero():
    assert eval_module.numeric_match("0", "0", 0.01) is True
    assert eval_module.numeric_match("0.001", "0", 0.01) is False


def test_multi_number_gold_any_match_wins():
    """The 3M capex-intensity gold carries three numbers; ONE match decides true."""
    assert eval_module.numeric_match("total assets ratio around 20%", GOLD_MULTI, 0.01) is True
    assert eval_module.numeric_match("revenues hit 500 this year", GOLD_MULTI, 0.01) is False
    assert eval_module.extract_numbers(GOLD_MULTI) == [(5.1, True), (20.0, True), (12.4, True)]


def test_no_number_cases_are_defined():
    assert eval_module.numeric_match("Revenue was 500", "Customer deposits", 0.01) is None
    assert eval_module.numeric_match("Yes", "sold 9.5 times in FY2022", 0.01) is False
    assert (
        eval_module.numeric_match(prompts.INSUFFICIENCY_STATEMENT, "0.69 times", 0.01) is None
    )
    # insufficiency wins over everything else, even a multi-number gold
    assert eval_module.numeric_match(prompts.INSUFFICIENCY_STATEMENT, GOLD_MULTI, 0.01) is None


def test_extraction_guards_years_and_letter_glue():
    bare = [(982.0, False)]
    assert eval_module.extract_numbers("982 stores") == bare
    assert eval_module.extract_numbers("in 2022") == []  # bare year (documented guard)
    assert eval_module.extract_numbers("FY2022 growth of 1.3%") == [(1.3, True)]  # glue+year
    assert eval_module.extract_numbers("MMM26") == []  # identifier glue (trading symbol)


def test_extraction_brand_token_and_money_shaped_scale():
    assert eval_module.extract_numbers("3M Company") == []  # brand glue: dropped entirely
    assert eval_module.extract_numbers("4K display") == []  # identifier glue: dropped
    assert eval_module.extract_numbers("$3M") == [(3_000_000.0, False)]  # money: scale trusted
    assert eval_module.extract_numbers("$0.5M") == [(500_000.0, False)]
    assert eval_module.extract_numbers("$1.5B is the gain") == [(1_500_000_000.0, False)]


def test_paren_and_minus_negatives():
    assert eval_module.extract_numbers("(2,724)") == [(-2724.0, False)]
    assert eval_module.extract_numbers("$(1.5B)") == [(-1_500_000_000.0, False)]
    assert eval_module.extract_numbers("declined to -14.76%") == [(-14.76, True)]
    # a non-money parenthetical reference never flips sign
    assert eval_module.extract_numbers("see item (1) below") == [(1.0, False)]


def test_citation_markers_stripped_from_the_answer_before_extraction():
    answer = "quick ratio is 0.69 times [1], up from 0.67 times [2]"
    assert eval_module.extract_numbers(prompts.CITATION_MARKERS.sub(" ", answer)) == [
        (0.69, False),
        (0.67, False),
    ]


# --- the row scorer ---------------------------------------------------------


def source(rank, doc_name, page):
    return {"rank": rank, "score": 0.5, "doc_name": doc_name, "page": page}


def question(fid, doc_name, *, pages, answer="0.69", qtype="domain-relevant"):
    return {
        "financebench_id": fid,
        "doc_name": doc_name,
        "question_type": qtype,
        "question": f"Q {fid}?",
        "answer": answer,
        "evidence": [
            {"doc_name": doc_name, "evidence_page_num": page} for page in pages
        ],
    }


def test_row_scorer_reports_filing_page_hits_and_page_mrr():
    """MRR is 1/rank of the FIRST gold-page chunk; filing hit is rank-blind."""
    one_page = question("fid_001", "DOC_A", pages=[56])  # served page 57
    scores = eval_module.score_row(
        [source(1, "DOC_A", 58), source(2, "DOC_A", 57)], one_page, offset=1
    )
    assert scores == {
        "filing_hit": True,
        "any_gold_page_hit": True,
        "all_gold_pages_hit": True,
        "page_mrr": 0.5,  # first gold page sits at rank 2
    }


def test_row_scorer_ties_take_the_first_rank():
    """Overlapping page hits never inflate MRR: the earliest gold-page rank decides."""
    two_pages = question("fid_002", "DOC_B", pages=[12, 14])  # served 13 and 15
    scores = eval_module.score_row(
        [source(1, "DOC_B", 20), source(2, "DOC_B", 15), source(3, "DOC_B", 13)],
        two_pages,
        offset=1,
    )
    assert scores["page_mrr"] == pytest.approx(1 / 2)  # rank 2, not rank 3
    assert scores["all_gold_pages_hit"] is True


def test_row_scorer_all_pages_requires_every_gold_page():
    partial = question("fid_003", "DOC_C", pages=[12, 14])  # served 13 and 15
    scores = eval_module.score_row(
        [source(1, "DOC_C", 13), source(2, "DOC_C", 99)], partial, offset=1
    )
    assert scores["any_gold_page_hit"] is True
    assert scores["all_gold_pages_hit"] is False  # 15 never retrieved
    assert scores["page_mrr"] == pytest.approx(1.0)


def test_row_scorer_missing_gold_page_scores_nothing():
    one_page = question("fid_004", "DOC_A", pages=[56])
    scores = eval_module.score_row(
        [source(1, "DOC_A", 10), source(2, "DOC_A", 99)], one_page, offset=1
    )
    assert scores == {
        "filing_hit": True,
        "any_gold_page_hit": False,
        "all_gold_pages_hit": False,
        "page_mrr": None,
    }


def test_row_scorer_wrong_doc_on_the_gold_page_is_no_page_hit():
    one_page = question("fid_005", "DOC_A", pages=[56])  # served 57
    scores = eval_module.score_row(
        [source(1, "DOC_OTHER", 57), source(2, "DOC_A", 58)], one_page, offset=1
    )
    assert scores["filing_hit"] is True  # DOC_A retrieved: filing hit regardless of page
    assert scores["any_gold_page_hit"] is False  # page 57 from the WRONG filing
    assert scores["page_mrr"] is None
    assert scores["all_gold_pages_hit"] is False


def test_row_scorer_consumes_the_config_offset_not_a_hardcode():
    one_page = question("fid_006", "DOC_A", pages=[12])  # offset 2 → served 14
    scores = eval_module.score_row([source(1, "DOC_A", 14)], one_page, offset=2)
    assert scores["any_gold_page_hit"] is True
    assert scores["page_mrr"] == pytest.approx(1.0)


def test_row_scorer_accepts_chunks_and_source_dicts_alike():
    from rag_core.interfaces import Chunk

    chunk = Chunk(
        doc_id="d", doc_name="DOC_A", page=57, section_path=[], chunk_hash="h", text="t"
    )
    one_page = question("fid_007", "DOC_A", pages=[56])
    assert eval_module.score_row([chunk], one_page, offset=1)["any_gold_page_hit"] is True
    assert eval_module.score_row([source(1, "DOC_A", 57)], one_page, offset=1)[
        "any_gold_page_hit"
    ] is True


# --- CSV contract -----------------------------------------------------------


def test_csv_columns_keep_the_contract_order():
    """Contract columns present and ordered: Question, type, gold doc/pages,
    retrieved docs/pages, hits, answer, gold answer, numeric_match."""
    columns = eval_module.CSV_COLUMNS
    contract = (
        "question",
        "type",
        "gold_doc",
        "gold_pages",
        "retrieved_docs",
        "retrieved_pages",
        "filing_hit",
        "any_gold_page_hit",
        "all_gold_pages_hit",
        "page_mrr",
        "answer",
        "gold_answer",
        "numeric_match",
    )
    positions = [columns.index(name) for name in contract]
    assert positions == sorted(positions)
    for name in ("financebench_id", "mode", "config"):
        assert name in columns


def test_csv_row_carries_the_contract_values():
    one_page = question(
        "fid_008", "DOC_A", pages=[56], answer="0.69 times", qtype="novel-generated"
    )
    answer = Answer(
        question="Q fid_008?",
        answer="The ratio is 0.69 [1].",
        insufficient=False,
        citations=[{"n": 1}],
        sources=[source(1, "DOC_A", 57)],
        mode="dense",
        top_k=3,
        reranked=False,
        config="testcfg",
        model="fake-chat",
        timings={},
    )
    scores = eval_module.score_row(answer.sources, one_page, offset=1)
    numeric = eval_module.numeric_match(answer.answer, one_page["answer"], 0.01)
    row = eval_module.csv_row(one_page, answer, scores, numeric, offset=1)

    assert row["financebench_id"] == "fid_008"
    assert row["mode"] == "dense" and row["config"] == "testcfg"
    assert row["question"] == "Q fid_008?" and row["type"] == "novel-generated"
    assert row["gold_doc"] == "DOC_A" and row["gold_pages"] == "56"
    assert row["gold_served_pages"] == "57"  # offset 1 consumed
    assert row["retrieved_docs"] == "DOC_A"
    assert row["retrieved_pages"] == "DOC_A:57"
    assert row["filing_hit"] == "true" and row["any_gold_page_hit"] == "true"
    assert row["all_gold_pages_hit"] == "true" and row["page_mrr"] == "1.0000"
    assert row["answer"] == "The ratio is 0.69 [1]." and row["gold_answer"] == "0.69 times"
    assert row["numeric_match"] == "true"


def test_csv_row_marked_n_a_when_not_applicable():
    text_only = question("fid_009", "DOC_A", pages=[1])
    text_only["answer"] = "Customer deposits"
    answer = Answer(
        question="Q fid_009?",
        answer="Customer deposits",
        insufficient=False,
        citations=[],
        sources=[source(1, "DOC_A", 2)],
        mode="hybrid",
        top_k=3,
        reranked=False,
        config="testcfg",
        model="fake-chat",
        timings={},
    )
    scores = eval_module.score_row(answer.sources, text_only, offset=1)
    numeric = eval_module.numeric_match(answer.answer, text_only["answer"], 0.01)
    assert numeric is None
    row = eval_module.csv_row(text_only, answer, scores, numeric, offset=1)
    assert row["numeric_match"] == "n-a"
    assert row["mode"] == "hybrid"


# --- selection --------------------------------------------------------------


def write_ids_file(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


QUESTIONS = [
    question("fid_001", "DOC_A", pages=[56], answer="0.69 times"),
    question("fid_002", "DOC_B", pages=[12, 14], answer=GOLD_MULTI, qtype="metrics-generated"),
    question("fid_003", "DOC_C", pages=[0], answer="Customer deposits", qtype="novel-generated"),
]


def tmp_eval_set(tmp_path: Path) -> Path:
    path = tmp_path / "eval_set.json"
    path.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    return path


def test_load_ids_skips_comments_blanks_and_dedupes(tmp_path):
    ids_file = write_ids_file(
        tmp_path / "ids.txt",
        [
            "# eval day-1 sample",
            "",
            "fid_001",
            "fid_002",
            "  # inline comment above",
            "fid_001",
        ],
    )
    assert eval_module.load_ids(ids_file) == ["fid_001", "fid_002"]


def test_select_identities_composes_ids_file_with_limit_seed_stably(tmp_path):
    ids_file = write_ids_file(tmp_path / "ids.txt", ["fid_003", "fid_002", "fid_001"])
    ids, by_id = eval_module.select_identities(
        QUESTIONS, ids_file=ids_file, limit=2
    )
    assert ids == ["fid_003", "fid_002"]  # head of the FILE order, never a reshuffle
    assert by_id["fid_001"]["financebench_id"] == "fid_001"
    # and without a limit the whole committed list stays in file order
    ids_full, _ = eval_module.select_identities(QUESTIONS, ids_file=ids_file)
    assert ids_full == ["fid_003", "fid_002", "fid_001"]


def test_select_identities_without_file_uses_eval_set_order(tmp_path):
    ids, _ = eval_module.select_identities(QUESTIONS, ids_file=None)
    assert ids == ["fid_001", "fid_002", "fid_003"]


def test_select_identities_unknown_id_and_bad_limit_error(tmp_path):
    ids_file = write_ids_file(tmp_path / "ids.txt", ["fid_001", "fid_offline"])
    with pytest.raises(ValueError, match="fid_offline"):
        eval_module.select_identities(QUESTIONS, ids_file=ids_file)
    with pytest.raises(ValueError, match="limit"):
        eval_module.select_identities(QUESTIONS, limit=0)


# --- the runner -------------------------------------------------------------


def canned_answer(qtext, *, sources, mode="dense", text="0.69", insufficient=False, top_k=3):
    return Answer(
        question=qtext,
        answer=text,
        insufficient=insufficient,
        citations=[{"n": i + 1} for i in range(len(sources))],
        sources=list(sources),
        mode=mode,
        top_k=top_k,
        reranked=False,
        config="testcfg",
        model="fake-chat",
        timings={"retrieve_ms": 1.0, "rerank_ms": None, "generate_ms": 2.0},
    )


ANSWERS = {
    "Q fid_001?": canned_answer(
        "Q fid_001?",
        sources=[source(1, "DOC_A", 58), source(2, "DOC_A", 57)],
        text="The ratio is 0.69 [1].",
    ),
    "Q fid_002?": canned_answer(
        "Q fid_002?",
        sources=[source(1, "DOC_B", 13), source(2, "DOC_OTHER", 1)],
        text="CAPEX/Revenue ratio is 5.1% [1].",
    ),
    "Q fid_003?": canned_answer(
        "Q fid_003?", sources=[source(1, "DOC_C", 1)], text="Customer deposits"
    ),
}


class ScriptedAnswer:
    """Fake `pipeline.answer` seam: canned Answers by question text, kwargs recorded."""

    def __init__(self, answers, *, raise_on=None, error=None):
        self.answers = answers
        self.raise_on = raise_on  # 1-based call count to raise on
        self.error = error
        self.calls = 0

    def __call__(self, question, config, **kwargs):
        self.calls += 1
        if self.raise_on is not None and self.calls == self.raise_on:
            raise self.error
        assert "mode" in kwargs
        return self.answers[question]


def run_dense(run, **kwargs) -> dict:
    """One deterministic-only dense round: the judged rail defaults `both` since
    ticket 02 — every deterministic-pass test pins `none` explicitly."""
    return eval_module.run_eval(
        make_config(),
        modes=("dense",),
        eval_set_path=run,
        results_dir=kwargs.pop("results_dir"),
        judge="none",
        **kwargs,
    )


def test_run_eval_answers_scores_and_writes_all_artifacts(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    outcome = run_dense(
        eval_set, results_dir=tmp_path / "results" / "eval", answer=ScriptedAnswer(ANSWERS)
    )

    results = tmp_path / "results" / "eval"
    assert (results / "testcfg_dense.csv").is_file()
    summary = json.loads((results / "testcfg_dense_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((results / "testcfg_dense_manifest.json").read_text(encoding="utf-8"))
    assert summary["config"] == "testcfg" and summary["mode"] == "dense" and summary["top_k"] == 3
    assert summary["overall"]["questions"] == 3

    run_record = manifest["runs"][0]
    assert manifest["config"] == "testcfg" and manifest["mode"] == "dense"
    assert run_record["stop"] == {"reason": "completed", "detail": ""}
    assert run_record["ids_in_play"] == ["fid_001", "fid_002", "fid_003"]
    assert run_record["rows_written"] == 3 and run_record["rows_already_scored"] == 0
    assert run_record["models"] == {"llm": "fake-chat", "embeddings": "fake-embed"}
    assert run_record["gold_page_offset"] == 1 and run_record["numeric_tolerance"] == 0.01
    assert run_record["request_counts"]["chats"] == 3
    assert run_record["config"] == "testcfg"
    assert outcome["runs"][0]["remaining_ids"] == []


def test_run_eval_row_scores_match_the_canned_retrieval(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    run_dense(
        eval_set, results_dir=tmp_path / "results" / "eval", answer=ScriptedAnswer(ANSWERS)
    )
    rows = list(
        csv.DictReader(
            (tmp_path / "results" / "eval" / "testcfg_dense.csv").open(encoding="utf-8")
        )
    )
    by_id = {row["financebench_id"]: row for row in rows}
    # fid_001: gold served page 57 at rank 2 → mrr 0.5, all pages covered
    assert by_id["fid_001"]["filing_hit"] == "true"
    assert by_id["fid_001"]["page_mrr"] == "0.5000"
    assert by_id["fid_001"]["all_gold_pages_hit"] == "true"
    assert by_id["fid_001"]["gold_pages"] == "56" and by_id["fid_001"]["gold_served_pages"] == "57"
    # fid_002: two gold pages (13/15), only 13 retrieved → all-pages miss, numeric true
    assert by_id["fid_002"]["any_gold_page_hit"] == "true"
    assert by_id["fid_002"]["all_gold_pages_hit"] == "false"
    assert by_id["fid_002"]["numeric_match"] == "true"  # 5.1% matched among multi-number gold
    # fid_003: gold answer without numbers → n-a excluded from the numeric rate
    assert by_id["fid_003"]["numeric_match"] == "n-a"


def test_run_eval_resume_skips_preexisting_rows_and_never_rewrites(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    run_dense(eval_set, results_dir=results_dir, answer=ScriptedAnswer(ANSWERS))

    csv_path = results_dir / "testcfg_dense.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    rows[0]["gold_answer"] = "PRE-EXISTING-MARK"  # tamper: must survive the rerun untouched
    with csv_path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=eval_module.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    outcome = run_dense(
        eval_set, results_dir=results_dir, answer=ScriptedAnswer(ANSWERS)
    )

    assert outcome["runs"][0]["rows_written"] == 0
    assert outcome["runs"][0]["rows_already_scored"] == 3
    kept = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(kept) == 3  # no duplicate rows appended
    assert kept[0]["gold_answer"] == "PRE-EXISTING-MARK"  # the marked row was never rewritten


def test_run_eval_limit_is_a_valid_partial_run_extending_cleanly(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    outcome = run_dense(
        eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        limit=2,
    )
    assert outcome["ids"] == ["fid_001", "fid_002"]
    outcome2 = run_dense(
        eval_set, results_dir=results_dir, answer=ScriptedAnswer(ANSWERS)
    )
    assert outcome2["ids"] == ["fid_001", "fid_002", "fid_003"]
    assert outcome2["runs"][0]["rows_already_scored"] == 2  # limit rows resumed, not redone
    csv_path = results_dir / "testcfg_dense.csv"
    assert len(list(csv.DictReader(csv_path.open(encoding="utf-8")))) == 3


def test_run_eval_daily_quota_429_stops_cleanly_keeping_rows(tmp_path):
    """The ADR-0002 raise path: a per-day 429 ends the run, rows stay, resume note lands."""
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    boom = ScriptedAnswer(
        ANSWERS,
        raise_on=3,
        error=TransportError(
            429,
            '{"error": {"usage": {"per-day": "limit"}}}',  # the DAILY-quota detail
        ),
    )
    outcome = run_dense(eval_set, results_dir=results_dir, answer=boom)

    run_record = outcome["runs"][0]
    assert run_record["stop"]["reason"] == "daily-quota-429"
    assert run_record["remaining_ids"] == ["fid_003"]  # the un-answered question remains
    assert run_record["rows_written"] == 2
    rows = list(
        csv.DictReader((results_dir / "testcfg_dense.csv").open(encoding="utf-8"))
    )
    assert [row["financebench_id"] for row in rows] == ["fid_001", "fid_002"]  # rows kept
    # resume note stored in the manifest alongside the stop record
    manifest = json.loads(
        (results_dir / "testcfg_dense_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["runs"][0]["stop"]["reason"] == "daily-quota-429"
    # and the summary still renders the completed rows
    summary = json.loads(
        (results_dir / "testcfg_dense_summary.json").read_text(encoding="utf-8")
    )
    assert summary["overall"]["questions"] == 2


def test_run_eval_resumes_after_a_daily_quota_stop(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    run_dense(
        eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(
            ANSWERS,
            raise_on=3,
            error=TransportError(429, "per-day"),
        ),
    )
    outcome = run_dense(
        eval_set, results_dir=results_dir, answer=ScriptedAnswer(ANSWERS)
    )  # the resume: the remaining question answers now
    assert outcome["runs"][0]["stop"]["reason"] == "completed"
    assert outcome["runs"][0]["rows_already_scored"] == 2
    manifest = json.loads(
        (results_dir / "testcfg_dense_manifest.json").read_text(encoding="utf-8")
    )
    assert [run["stop"]["reason"] for run in manifest["runs"]] == [
        "daily-quota-429",
        "completed",
    ]
    assert len(list(csv.DictReader(
        (results_dir / "testcfg_dense.csv").open(encoding="utf-8")
    ))) == 3


def test_run_eval_transport_error_exhausted_backoff_stops_with_error_reason(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    boom = ScriptedAnswer(
        ANSWERS,
        raise_on=2,
        error=TransportError(502, "Failed to generate completions"),
    )
    outcome = run_dense(
        eval_set, results_dir=tmp_path / "results" / "eval", answer=boom
    )
    run_record = outcome["runs"][0]
    assert run_record["stop"]["reason"] == "transport-error"  # not the daily-quota path
    assert run_record["remaining_ids"] == ["fid_002", "fid_003"]


def test_run_eval_ids_file_selects_a_subset_deterministically(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    ids_file = write_ids_file(tmp_path / "sample.txt", ["# day-1", "fid_003", "fid_001"])
    outcome = run_dense(
        eval_set,
        results_dir=tmp_path / "results" / "eval",
        answer=ScriptedAnswer(ANSWERS),
        ids_file=ids_file,
    )
    assert outcome["ids"] == ["fid_003", "fid_001"]
    rows = list(
        csv.DictReader(
            (tmp_path / "results" / "eval" / "testcfg_dense.csv").open(encoding="utf-8")
        )
    )
    assert [row["financebench_id"] for row in rows] == ["fid_003", "fid_001"]


def test_run_eval_records_config_offset_and_summary_type_breakdown(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    questions = json.loads(eval_set.read_text(encoding="utf-8"))
    questions[0]["evidence"][0]["evidence_page_num"] = 12  # served 14 under offset 2
    eval_set.write_text(json.dumps(questions), encoding="utf-8")
    answers = dict(ANSWERS)
    answers["Q fid_001?"] = canned_answer(
        "Q fid_001?", sources=[source(1, "DOC_A", 14)], text="0.69 [1]."
    )
    results_dir = tmp_path / "results" / "eval"
    run = eval_module.run_eval(
        make_config(gold_page_offset=2),
        modes=("dense",),
        eval_set_path=eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(answers),
        judge="none",
    )
    assert run["runs"][0]["gold_page_offset"] == 2  # consumed from config, not hardcoded
    rows = list(
        csv.DictReader((results_dir / "testcfg_dense.csv").open(encoding="utf-8"))
    )
    assert rows[0]["gold_served_pages"] == "14"  # offset USING the config value
    assert rows[0]["any_gold_page_hit"] == "true"

    summary = json.loads(
        (results_dir / "testcfg_dense_summary.json").read_text(encoding="utf-8")
    )
    by_type = summary["by_question_type"]
    assert set(by_type) == {"domain-relevant", "metrics-generated", "novel-generated"}
    assert by_type["domain-relevant"]["page_mrr"] == 1.0
    assert summary["overall"]["numeric_applicable"] == 2  # fid_003's n-a excluded
    assert summary["overall"]["numeric_match"] == 1.0
    assert summary["overall"]["numeric_na"] == 1
    assert summary["overall"]["filing_hit"] == 1.0
    # fid_002/003's gold pages shifted by the offset too; only fid_001's source matches
    assert summary["overall"]["any_gold_page_hit"] == pytest.approx(1 / 3)


def test_run_eval_none_round_writes_the_summary_csv_judged_cells_marked_absent(tmp_path):
    """A deterministic-only round (ticket 02's none shape: the summary JSON
    rewritten WITHOUT the `judge` key) writes the HUMAN summary CSV beside it
    from the SAME dict — deterministic cells exact, judged cells absent-marked
    (n-a means, 0 coverage counts), never rendered as zeroes."""
    from rag_core import eval_summary

    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    outcome = run_dense(eval_set, results_dir=results_dir, answer=ScriptedAnswer(ANSWERS))

    summary = json.loads(
        (results_dir / "testcfg_dense_summary.json").read_text(encoding="utf-8")
    )
    assert "judge" not in summary  # a deterministic-only round carries no rates
    path = results_dir / "testcfg_dense_summary.csv"
    assert outcome["runs"][0]["summary_csv"] == str(path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == list(eval_summary.SUMMARY_COLUMNS)
    assert [row["question_type"] for row in rows] == [
        "domain-relevant",
        "metrics-generated",
        "novel-generated",
        "overall",
    ]
    overall = rows[-1]
    assert overall["n"] == "3"
    assert overall["filing"] == "1.0000" and overall["any_pg"] == "1.0000"
    assert overall["all_pg"] == "0.6667"
    assert overall["page_mrr"] == "0.8333" and overall["page_mrr_ranked"] == "3"
    for metric in ("accuracy", "refusal_rate", "incorrect_rate"):
        assert overall[metric] == "n-a"
        assert overall[f"{metric}_judged"] == "0"
    per_type = rows[0]
    assert per_type["page_mrr"] == "0.5000" and per_type["page_mrr_ranked"] == "1"


def test_run_eval_writes_baseline_marker_pointing_at_its_artifacts(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    eval_module.run_eval(
        make_config(),
        modes=("dense",),
        eval_set_path=eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        mark_baseline=True,
        judge="none",
    )
    baseline = json.loads((results_dir / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["baseline"] is True
    assert baseline["mode"] == "dense" and baseline["config"] == "testcfg"
    assert baseline["top_k"] == 3
    assert baseline["models"] == {"llm": "fake-chat", "embeddings": "fake-embed"}
    assert baseline["question_ids"] == ["fid_001", "fid_002", "fid_003"]

    # the WHOLE artifact family (ticket 05): ledger, judge sidecar, report, both
    # summary surfaces, manifest — every path forward-slashed so the marker
    # travels across OSes; a `--judge none` round wrote no sidecar, so THAT one
    # path is recorded without a file behind it yet
    family = {
        "csv": "testcfg_dense.csv",
        "judge_csv": "testcfg_dense_judge.csv",
        "report": "testcfg_dense_report.csv",
        "summary": "testcfg_dense_summary.json",
        "summary_csv": "testcfg_dense_summary.csv",
        "manifest": "testcfg_dense_manifest.json",
    }
    for key, name in family.items():
        assert baseline[key] == str(results_dir / name).replace("\\", "/")
        assert "\\" not in baseline[key]  # the marker travels across OSes
        if key != "judge_csv":
            assert Path(baseline[key]).is_file()

    # the metrics snapshot: the deterministic block verbatim, plus the judge
    # block with zero counts and null rates (the JSON world's n-a)
    metrics = baseline["metrics"]
    summary = json.loads(
        (results_dir / "testcfg_dense_summary.json").read_text(encoding="utf-8")
    )
    for name, value in summary["overall"].items():
        assert metrics[name] == value  # the deterministic block rides verbatim
    assert metrics["judge"]["answer_verdict"] == {
        "correct": 0,
        "incorrect": 0,
        "refusal": 0,
        "na": 0,
    }
    for metric in ("accuracy", "refusal_rate", "incorrect_rate"):
        assert metrics["judge"][metric] == {"rate": None, "judged": 0, "na": 0}
    marker_text = (results_dir / "baseline.json").read_text(encoding="utf-8")
    assert "context_recall" not in marker_text  # the retired judged names are gone
    assert "context_precision" not in marker_text
    for retired in ("faithfulness", "answer_precision", "answer_recall"):
        assert retired not in marker_text


class VerdictJudge:
    """Injected verdict engine: one scripted class per row (reason discarded)."""

    model = "fake-judge"

    def __init__(self, verdicts=None):
        self.verdicts = dict(verdicts or {})
        self.calls = 0
        self.retries = 0

    async def verdict(self, *, question, reference, response):
        self.calls += 1
        return SimpleNamespace(
            value=self.verdicts.get(question, "correct"),
            reason="RATIONALE-not-persisted",
        )


class QuotaJudge:
    """The first verdict call hits the daily-quota stop."""

    model = "fake-judge"

    def __init__(self):
        self.calls = 0
        self.retries = 0

    async def verdict(self, *, question, reference, response):
        self.calls += 1
        raise TransportError(429, "HTTP request failed [429]: per-day limit exhausted")


def test_run_eval_baseline_marker_carries_the_judged_block_verbatim(tmp_path):
    """The marker and the summary cannot disagree: the judge block is copied."""
    results_dir = tmp_path / "results" / "eval"
    eval_module.run_eval(
        make_config(),
        modes=("dense",),
        eval_set_path=tmp_eval_set(tmp_path),
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        judge="both",
        judge_factory=lambda config: VerdictJudge(),
        mark_baseline=True,
    )

    summary = json.loads(
        (results_dir / "testcfg_dense_summary.json").read_text(encoding="utf-8")
    )
    baseline = json.loads((results_dir / "baseline.json").read_text(encoding="utf-8"))
    for name, value in summary["overall"].items():
        assert baseline["metrics"][name] == value  # deterministic block verbatim
    assert baseline["metrics"]["judge"] == summary["judge"]["overall"]  # judged block verbatim
    block = baseline["metrics"]["judge"]
    assert block["answer_verdict"] == {
        "correct": 3,
        "incorrect": 0,
        "refusal": 0,
        "na": 0,
    }
    assert block["accuracy"] == {"rate": 1.0, "judged": 3, "na": 0}
    assert block["refusal_rate"] == {"rate": 0.0, "judged": 3, "na": 0}
    assert block["incorrect_rate"] == {"rate": 0.0, "judged": 3, "na": 0}

    marker_text = (results_dir / "baseline.json").read_text(encoding="utf-8")
    for retired in (
        "faithfulness",
        "answer_precision",
        "answer_recall",
        "context_replay",
    ):
        assert retired not in marker_text


def test_run_eval_refuses_to_mark_a_judged_quota_stop_as_the_baseline(tmp_path):
    """A partial judged round is resumable, never THE Baseline."""
    results_dir = tmp_path / "results" / "eval"
    with pytest.raises(ValueError, match="partial judged round"):
        eval_module.run_eval(
            make_config(),
            modes=("dense",),
            eval_set_path=tmp_eval_set(tmp_path),
            results_dir=results_dir,
            answer=ScriptedAnswer(ANSWERS),
            judge="both",
            judge_factory=lambda config: QuotaJudge(),
            mark_baseline=True,
        )
    assert not (results_dir / "baseline.json").exists()
    assert (results_dir / "testcfg_dense_judge_manifest.json").is_file()  # resume state kept


def test_run_eval_refuses_to_mark_a_judge_error_row_as_the_baseline(tmp_path):
    """A completed pass with an n-a verdict row is still incomplete for the bar."""
    results_dir = tmp_path / "results" / "eval"
    judge = VerdictJudge({"Q fid_002?": "partially-correct"})
    with pytest.raises(ValueError, match="have no verdict"):
        eval_module.run_eval(
            make_config(),
            modes=("dense",),
            eval_set_path=tmp_eval_set(tmp_path),
            results_dir=results_dir,
            answer=ScriptedAnswer(ANSWERS),
            judge="both",
            judge_factory=lambda config: judge,
            mark_baseline=True,
        )
    assert not (results_dir / "baseline.json").exists()


def test_run_eval_no_baseline_marker_without_the_flag(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    eval_module.run_eval(
        make_config(),
        eval_set_path=eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        judge="none",
    )
    assert not (results_dir / "baseline.json").exists()  # never written without the flag

    # an old marker is SILENT EVIDENCE ONLY (ticket 05): a flagless rerun reads
    # the old run's evidence and never re-marks or rewrites it
    old_marker = results_dir / "baseline.json"
    old_text = '{"baseline": true, "mode": "dense", "metrics": {"questions": 74}}'
    old_marker.write_text(old_text, encoding="utf-8")
    eval_module.run_eval(
        make_config(),
        eval_set_path=eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        judge="none",
    )
    assert old_marker.read_text(encoding="utf-8") == old_text  # untouched, byte for byte


def test_summary_renders_console_table_for_both_rate_families(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    eval_module.run_eval(
        make_config(),
        eval_set_path=eval_set,
        results_dir=results_dir,
        answer=ScriptedAnswer(ANSWERS),
        judge="none",
    )
    rendered = eval_module.format_summary(
        json.loads((results_dir / "testcfg_dense_summary.json").read_text(encoding="utf-8"))
    )
    assert "config=testcfg" in rendered and "| mode=dense" in rendered
    assert "overall" in rendered and "domain-relevant" in rendered
    assert rendered.count("%") >= 3  # filing/any/all rates render as percentages


def test_zero_source_insufficiency_scores_a_full_miss_row(tmp_path):
    eval_set = tmp_eval_set(tmp_path)
    answers = dict(ANSWERS)
    answers["Q fid_002?"] = canned_answer(
        "Q fid_002?", sources=[], text=prompts.INSUFFICIENCY_STATEMENT, insufficient=True
    )
    run = eval_module.run_eval(
        make_config(),
        eval_set_path=eval_set,
        results_dir=tmp_path / "results" / "eval",
        answer=ScriptedAnswer(answers),
        judge="none",
    )
    assert run["runs"][0]["request_counts"]["chats"] == 2  # the zero-source row spent none
    rows = list(
        csv.DictReader(
            (tmp_path / "results" / "eval" / "testcfg_dense.csv").open(encoding="utf-8")
        )
    )
    miss = rows[1]
    assert miss["insufficient"] == "true"
    assert miss["filing_hit"] == "false" and miss["any_gold_page_hit"] == "false"
    assert miss["page_mrr"] == "" and miss["numeric_match"] == "n-a"


def test_run_eval_default_judge_fails_loudly_without_a_judge_block(tmp_path):
    """--judge both is the DEFAULT rail: a config without a usable
    eval.judge_llm fails loudly at judged-engine construction — AFTER the
    deterministic pass completed (the ledger keeps the answers; no judged row is
    half-written), so fixing the config and rerunning resumes cleanly."""
    eval_set = tmp_eval_set(tmp_path)
    results_dir = tmp_path / "results" / "eval"
    answers = ScriptedAnswer(ANSWERS)
    with pytest.raises(ValueError, match="eval.judge_llm is not usable"):
        eval_module.run_eval(
            make_config(),
            eval_set_path=eval_set,
            results_dir=results_dir,
            answer=answers,
            retriever=object(),  # never reached: the judged engine build fails first
        )
    rows = list(csv.DictReader((results_dir / "testcfg_dense.csv").open(encoding="utf-8")))
    assert [row["financebench_id"] for row in rows] == ["fid_001", "fid_002", "fid_003"]
    assert answers.calls == 3  # the whole deterministic pass ran before the failure
    assert not (results_dir / "testcfg_dense_judge.csv").exists()


def test_run_eval_rejects_an_unknown_judge_choice_before_answering(tmp_path):
    """The runner validates the judged-rail choice BEFORE any round work: an
    illegal value answers nothing and writes nothing."""
    eval_set = tmp_eval_set(tmp_path)
    answers = ScriptedAnswer(ANSWERS)
    with pytest.raises(ValueError, match="judge must be one of"):
        eval_module.run_eval(
            make_config(),
            eval_set_path=eval_set,
            results_dir=tmp_path / "results" / "eval",
            answer=answers,
            judge="ragas",
        )
    assert answers.calls == 0
    assert not (tmp_path / "results" / "eval" / "testcfg_dense.csv").exists()


# --- apps.eval: thin argv wiring over the seam ------------------------------


def test_eval_run_argv_defaults():
    from apps.eval.__main__ import build_parser

    args = build_parser().parse_args(["run"])
    assert args.config == "default"
    assert args.mode == "dense"
    assert args.judge == "both"  # the judged rail is the round's default
    assert args.limit is None
    assert args.ids_file is None
    assert args.mark_baseline is False
    assert args.results_dir == "results/eval"


def test_eval_run_argv_mode_both_ids_file_and_baseline(tmp_path):
    from apps.eval.__main__ import build_parser

    args = build_parser().parse_args(
        [
            "run",
            "--mode",
            "both",
            "--limit",
            "5",
            "--ids-file",
            str(tmp_path / "sample.txt"),
            "--mark-baseline",
            "--config",
            "hosted",
        ]
    )
    assert args.mode == "both"
    assert args.limit == 5
    assert args.ids_file == str(tmp_path / "sample.txt")
    assert args.mark_baseline is True
    assert args.config == "hosted"


def test_eval_run_help_keeps_advertising_the_surface():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "apps.eval", "run", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--limit" in result.stdout
    assert "--ids-file" in result.stdout
    assert "--mark-baseline" in result.stdout
    assert "--mode" in result.stdout


def test_eval_run_delegates_to_run_eval_and_maps_exit_codes(tmp_path, monkeypatch):
    import apps.eval.__main__ as evalapp

    seen = {}

    def fake_run_eval(config, **kwargs):
        seen["config"] = config.name
        seen["kwargs"] = kwargs
        return {"runs": [{"stop": {"reason": "completed"}}], "config": config.name}

    monkeypatch.setattr(evalapp.eval_module, "run_eval", fake_run_eval)
    assert evalapp.main(["run", "--config", "alpha", "--mode", "hybrid", "--limit", "2"]) == 0
    assert seen["config"] == "alpha"
    assert seen["kwargs"]["modes"] == ("hybrid",)
    assert seen["kwargs"]["limit"] == 2
    assert seen["kwargs"]["judge"] == "both"  # the judged rail rides the default

    # mode=both expands to the two baseline-comparable modes
    evalapp.main(["run", "--mode", "both"])
    assert seen["kwargs"]["modes"] == ("dense", "hybrid")

    # --judge flows into the seam verbatim; --mode and --judge stay orthogonal
    evalapp.main(["run", "--judge", "none", "--mode", "hybrid"])
    assert seen["kwargs"]["judge"] == "none" and seen["kwargs"]["modes"] == ("hybrid",)
    evalapp.main(["run", "--judge", "dense", "--mode", "both"])
    assert seen["kwargs"]["judge"] == "dense" and seen["kwargs"]["modes"] == ("dense", "hybrid")

    # a transport error stop maps to a non-zero exit
    def failing_run_eval(config, **kwargs):
        return {"runs": [{"stop": {"reason": "transport-error"}}], "config": config.name}

    monkeypatch.setattr(evalapp.eval_module, "run_eval", failing_run_eval)
    assert evalapp.main(["run"]) == 1
    # and the daily-quota stop is a NORMAL completion for the CLI (rows kept, resumeable)
    def quota_run_eval(config, **kwargs):
        return {"runs": [{"stop": {"reason": "daily-quota-429"}}], "config": config.name}

    monkeypatch.setattr(evalapp.eval_module, "run_eval", quota_run_eval)
    assert evalapp.main(["run"]) == 0
