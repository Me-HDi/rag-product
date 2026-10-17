"""Selection contract: greedy doc-selection derivation, eval-set filter, artifact writers.

Pure-function scope per spec Testing Decisions: the greedy doc-selection derivation,
plus the membership filter backing the covered-Question count and the eval set.
Synthetic fixtures only — the real dataset is validated by the acceptance run, not here.
"""

import json
import random

from rag_core.selection import (
    covered_questions,
    greedy_selection,
    write_docs_list,
    write_eval_set,
)


def question(n: int, doc_name: str):
    """A minimal Question record, FinanceBench-shaped."""
    return {
        "financebench_id": f"financebench_id_{n:05d}",
        "doc_name": doc_name,
        "evidence": [{"doc_name": doc_name, "evidence_page_num": 0}],
    }


def make_questions(*spec: tuple[str, int]):
    """Fixture questions: ('DOC_NAME', per-doc question count) pairs, file order kept."""
    questions, n = [], 1
    for doc_name, count in spec:
        for _ in range(count):
            questions.append(question(n, doc_name))
            n += 1
    return questions


def test_greedy_picks_filings_by_marginal_coverage():
    questions = make_questions(
        ("AES_2022_10K", 4), ("3M_2022_10K", 3), ("MGM_2022_10K", 2), ("NIKE_2022_10K", 1)
    )

    picks = greedy_selection(questions, target=4)

    assert picks == ["AES_2022_10K", "3M_2022_10K", "MGM_2022_10K", "NIKE_2022_10K"]


def test_greedy_tie_break_selects_the_greatest_doc_name():
    # Three-way tie at pick 1, two-way at pick 2: lexicographically greatest wins each
    # time. Same tie structure as the verified facts.md plan (BOEING > AMERICANEXPRESS
    # > AMD on equal +7 coverage, in that order).
    questions = make_questions(
        ("BOEING_2022_10K", 7),
        ("AMERICANEXPRESS_2022_10K", 7),
        ("AMD_2022_10K", 7),
        ("MGMRESORTS_2022Q4_EARNINGS", 3),
    )

    picks = greedy_selection(questions, target=4)

    assert picks == [
        "BOEING_2022_10K",
        "AMERICANEXPRESS_2022_10K",
        "AMD_2022_10K",
        "MGMRESORTS_2022Q4_EARNINGS",
    ]


def test_greedy_is_deterministic_regardless_of_question_order():
    questions = make_questions(
        ("AMD_2022_10K", 3), ("BOEING_2022_10K", 3), ("AMCOR_2023_10K", 2)
    )
    shuffled = list(questions)
    random.Random(7).shuffle(shuffled)

    assert greedy_selection(shuffled, target=3) == greedy_selection(questions, target=3)
    assert greedy_selection(questions, target=3) == [
        "BOEING_2022_10K",
        "AMD_2022_10K",
        "AMCOR_2023_10K",
    ]


def test_greedy_stops_when_no_filing_covers_a_new_question():
    questions = make_questions(("AMD_2022_10K", 2), ("3M_2022_10K", 1))

    picks = greedy_selection(questions, target=10)

    assert picks == ["AMD_2022_10K", "3M_2022_10K"]


def test_greedy_with_target_zero_selects_nothing():
    questions = make_questions(("AMD_2022_10K", 1))

    assert greedy_selection(questions, target=0) == []


def test_covered_questions_keep_full_records_in_file_order():
    questions = make_questions(
        ("AMD_2022_10K", 2), ("BOEING_2022_10K", 1), ("AMCOR_2023_10K", 1)
    )
    # selection order is the pick order, not the file order

    covered = covered_questions(questions, ["AMCOR_2023_10K", "AMD_2022_10K"])

    assert covered == [questions[0], questions[1], questions[3]]


def test_covered_questions_empty_selection_covers_nothing():
    questions = make_questions(("AMD_2022_10K", 2))

    assert covered_questions(questions, []) == []


def test_write_docs_list_one_doc_name_per_line_in_pick_order(tmp_path):
    path = tmp_path / "configs" / "docs_20.txt"

    write_docs_list(path, ["AMD_2022_10K", "BOEING_2022_10K"])

    assert path.read_text(encoding="utf-8") == "AMD_2022_10K\nBOEING_2022_10K\n"


def test_write_eval_set_serializes_the_full_question_records(tmp_path):
    questions = make_questions(("AMD_2022_10K", 1), ("BOEING_2022_10K", 1))
    path = tmp_path / "data" / "eval_set.json"

    write_eval_set(path, [questions[1]])

    assert json.loads(path.read_text(encoding="utf-8")) == [questions[1]]
