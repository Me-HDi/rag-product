"""Greedy doc-selection derivation and eval-set materialization (pure functions).

A Question is covered when its own Filing (doc_name) is in the doc-selection list —
FinanceBench evidence always lives in the question's own filing, so the top-level
doc_name decides coverage (verified dataset fact).

Greedy rule: at each step select the Filing covering the most not-yet-covered
Questions, until `target` Filings are picked or no remaining Filing adds coverage.
Tie-break, for equal coverage gain: the lexicographically GREATEST doc_name is
selected. This rule is validated to reproduce the verified greedy plan in
`.scratch/financebench/facts.md` exactly (a three-way tie at +7 and ties through the
+3/+2 rungs; smaller-name and file-order tie-breaks both misorder that plan) — it is
a documented, deterministic choice, not an accident of iteration order.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

DOC_SELECTION_LIST = Path("configs") / "docs_20.txt"
EVAL_SET_PATH = Path("data") / "eval_set.json"


def greedy_selection(
    questions: Sequence[Mapping[str, Any]], target: int = 20
) -> list[str]:
    """Return up to `target` doc_names picked by maximal marginal coverage, in pick order.

    Deterministic: the result depends only on the multiset of question doc_names, not
    on their order in the input.
    """
    questions_per_doc: dict[str, set[int]] = defaultdict(set)
    for index, question in enumerate(questions):
        questions_per_doc[str(question["doc_name"])].add(index)

    picks: list[str] = []
    covered: set[int] = set()
    while len(picks) < min(target, len(questions_per_doc)):
        doc_name = max(
            questions_per_doc, key=lambda doc: (len(questions_per_doc[doc] - covered), doc)
        )
        if not questions_per_doc[doc_name] - covered:
            break
        picks.append(doc_name)
        covered |= questions_per_doc[doc_name]
    return picks


def covered_questions(
    questions: Iterable[Mapping[str, Any]], doc_selection: Iterable[str]
) -> list[Mapping[str, Any]]:
    """The Questions whose Filing is in the doc-selection list (eval set), file order kept."""
    selected = set(doc_selection)
    return [question for question in questions if str(question["doc_name"]) in selected]


def write_docs_list(path: Path, doc_selection: Sequence[str]) -> None:
    """Write the doc-selection list artifact: one doc_name per line, in pick order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{doc_name}\n" for doc_name in doc_selection), encoding="utf-8")


def write_eval_set(path: Path, covered: Sequence[Mapping[str, Any]]) -> None:
    """Write the eval-set artifact: the full Question records, JSON list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        [record for record in covered], ensure_ascii=False, indent=2
    )
    path.write_text(payload + "\n", encoding="utf-8")
