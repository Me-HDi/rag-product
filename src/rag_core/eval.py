"""Deterministic evaluation: metric-row scorer, numeric match, resumable eval runner.

Metric definitions (spec Implementation Decisions; GLOSSARY.md fixes the names):

- `filing_hit` (filing-level): the Question's gold Filing (its doc_name) appears
  among the retrieved Chunks — rank-blind within the top-k the pipeline returned.
- `any_gold_page_hit` (served-page hit@k, reported as "any gold page"): at least
  one retrieved Chunk sits on a mapped gold page OF THE GOLD FILING. Served pages
  map from gold pages through the config's confirmed additive offset —
  `served = gold + offset` (gold 0-indexed, served 1-indexed) via
  `page_offset.served_page` (the ticket-05 verdict). The offset is consumed from
  config (`gold_page_offset`), never hardcoded.
- `all_gold_pages_hit` ("all gold pages"): EVERY gold page's served page is
  retrieved somewhere within the top-k (set coverage, rank-blind) — a Question
  whose Evidence spans several pages needs every page, not just one.
- `page_mrr` (page-level MRR): 1 / rank of the FIRST retrieved Chunk sitting on a
  mapped gold page of the gold Filing; None when no retrieved Chunk does. Ties
  are positional ranks, so overlapping page hits never inflate it — the first
  gold-page rank decides. The summary's `page_mrr` is the MEAN over rows with a
  value (rows without any gold-page hit are excluded and counted out).
- `numeric_match`: numbers extracted from the answer and the gold answer and
  compared under a RELATIVE tolerance (config `numeric_tolerance`, default
  0.01 = 1%), boundary INCLUSIVE: `|answer − gold| <= tolerance × |gold|` (a zero
  gold matches only an exact zero — relative tolerance is undefined there).
  Extraction normalizes thousands separators (`1,234`), currency symbols
  ($/€/£ both sides of the number), percent flags (`5.1%`, `5.1 percent`) and
  scale suffixes (`$1.5B`, `$1.5 billion`, `0.5M`, `2 trillion` multiply the
  face value). Percent and plain numbers cross-normalize only through the %
  flag: `0.051` ≡ `5.1%`, but a plain `5.1` against a gold `5.1%` does NOT
  match — the unit claim itself is wrong. Parenthesized negatives — the
  balance-sheet `(-2,724)` shape — sign the number negative when the token is
  money-shaped (currency, comma-grouped, decimal) and a closing paren confirms
  soon after; a leading `-` signs unconditionally; bare `(1)` references are
  list numbering, never a negative.
  Match rule — the multi-number case (a gold answer can carry several metrics,
  e.g. the 3M capex-intensity gold carries three numbers): AT LEAST ONE gold
  number matching some answer number decides TRUE. Rounded variants pass when
  within tolerance. Not-applicable (`n-a`): the answer IS the insufficiency
  escape (`prompts.is_insufficient` — the numeric capability was not exercised)
  or the gold answer carries NO number at all (nothing numeric to verify); the
  summary's numeric rate excludes n-a rows. When the gold HAS numbers and the
  answer states none (and did not take the insufficiency escape) → plain FALSE.
  Three documented false-positive guards cut form-noise numbers: bare integers
  1900..2099 (no currency, grouping, decimal, scale or % context) are presumed
  years and dropped; a bare number glued directly to a preceding letter (Q2,
  FY2022, MMM26) is an identifier, not a claim, and dropped; a bare K/M/B/T
  letter-suffix with no money shape (`3M` the company) is dropped entirely —
  only money-shaped numbers ($/comma/decimal) trust the suffix.

The runner (`run_eval`) iterates the eval set with a named config, calls
`rag_core.pipeline.answer` for every Question (temperature 0 is pinned at the
adapter), scores each row, and APPENDS it to a per-(config, mode) CSV keyed by
`(financebench_id, mode)` — append-only and resumable: pre-existing rows are
skipped on rerun, never rewritten. A daily-quota 429 (the
`embeddings.TransportError` the ADR-0002 policy raises when its detail carries
`per-day`) STOPS the run cleanly keeping every completed row, with the resume
state (done vs remaining) printed and stored in the run manifest; transient
408/425/5xx flicker never reaches the runner (the adapters absorb it with
backoff). Run metadata — resolved config name, model names, mode, top_k, date,
the exact Question ids in play, and request-count lower bounds (retries are not
instrumented) — travels in the run manifest and the summary file.
The judged pass rides the runner as a BUILT-IN rail (`--judge
none|dense|hybrid|both`, default `both`, replacing the old `--ragas` flag):
after every answer pass, the modes BOTH selected by `--judge` AND answered run
their judged pass (`rag_core.judging.run_judge`) — an append-only judge file
per (config, mode) resumed by (financebench_id, mode) exactly like the ledger,
holding one Answer Verdict per row (refusals included, no retriever or
contexts involved); each pass's record (exact judge calls/retries, remaining
ids on a stop, the judge-file path) lands in the per-(config, mode) judged
manifest and on the run outcome's `runs[i]["judge"]`. `--judge none` is a
deterministic-only round: zero judge calls, no judged artifacts. A judged
daily-quota 429 stops the pass cleanly keeping every judged row (resumable);
judged transport failures exit non-zero. `--mode` and `--judge` stay
orthogonal (`--mode hybrid --judge both` answers and judges hybrid only).
After each mode's passes the per-(config, mode) REPORT CSV
(`<config>_<mode>_report.csv`) is REWRITTEN fresh from the append-only sources
(`rag_core.reporting`: ledger + judge sidecar joined on (financebench_id, mode)
— never a source of truth), its judged cells `n-a` wherever no judged row
exists (`--judge none` rounds render deterministic-only), and the report path
rides the run record beside the ledger/summary/manifests.
`--mark-baseline` writes `results/eval/baseline.json`, the durable,
self-describing pointer at THE official baseline-to-beat (the dense run): the
whole artifact family's paths (ledger, judge sidecar, report, both summary
surfaces, manifest), the config, the models, the Question ids, and the metrics
snapshot under the new suite's names; a later run supersedes the baseline by
writing a new one, and without the flag an old marker is silent evidence only.

The summary is ONE dict per (config, mode) (`summarize`) rendered three ways:
the canonical summary JSON, the HUMAN summary CSV
(`<config>_<mode>_summary.csv`, written by `rag_core.eval_summary` from the
SAME dict), and the ONE console table whose column set matches the CSV —
`--judge none` rounds render with the judged columns absent-but-marked, never
as zeroes.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_core import page_offset, prompts, reporting
from rag_core.embeddings import TransportError
from rag_core.eval_summary import (  # the summary surfaces
    NA,
    format_summary,
    judge_block,
    summary_csv_path,
    summary_json_path,
    write_summary_csv,
)
from rag_core.pipeline import Answer
from rag_core.pipeline import answer as pipeline_answer
from rag_core.selection import EVAL_SET_PATH

DEFAULT_RESULTS_DIR = Path("results") / "eval"
BASELINE_FILE = "baseline.json"
DEFAULT_TOP_K = 8
DEFAULT_ANSWER_LIMIT = 1

# --- the judged rail: --judge none|dense|hybrid|both --------------------------

JUDGE_CHOICES = ("none", "dense", "hybrid", "both")

# The judged modes each --judge choice selects: none keeps the round
# deterministic-only (zero judge calls, no judged artifacts); dense/hybrid
# narrow the judged spend at one mode; both (the DEFAULT) judges every mode the
# run answered. --mode and --judge stay orthogonal: a mode's judged pass runs
# only when it was BOTH answered (in `modes`) and selected here.
JUDGED_MODES: dict[str, tuple[str, ...]] = {
    "none": (),
    "dense": ("dense",),
    "hybrid": ("hybrid",),
    "both": ("dense", "hybrid"),
}

# --- numeric extraction -------------------------------------------------------

SCALE_WORDS = {
    "THOUSAND": 1_000.0,
    "MILLION": 1_000_000.0,
    "BILLION": 1_000_000_000.0,
    "TRILLION": 1_000_000_000_000.0,
}
SCALE_LETTERS = {"K": 1_000.0, "M": 1_000_000.0, "B": 1_000_000_000.0, "T": 1_000_000_000_000.0}
YEAR_MIN, YEAR_MAX = 1900, 2099  # bare integers in this range are presumed years
PAREN_SIGN_LOOKAHEAD = 4  # characters scanned after a token for its closing paren

NUMBER_RE = re.compile(
    r"""(?P<neg>\(\s*)?\s*(?P<minus>-)?\s*(?P<currency>[$€£])?\s*(?P<minus2>-)?
        (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
        (?:\s*(?P<word>billion|million|trillion|thousand)\b
          |\s*(?P<pct>%|percent(?:age)?\b|pct\b)
          |(?P<letter>[KMBT])\b)?""",
    re.IGNORECASE | re.VERBOSE,
)


def _closes_paren(text: str, end: int) -> bool:
    """Whether a closing paren confirms the sign soon after a parenthesized token."""
    tail = [char for char in text[end : end + PAREN_SIGN_LOOKAHEAD] if not char.isspace()]
    return bool(tail) and tail[0] == ")"


def _money_shaped(grouped: bool, decimal: bool, currency: bool, pct: bool) -> bool:
    """Whether the token carries money context ($/comma/decimal/%): suffixes trust it."""
    return currency or grouped or decimal or pct


def extract_numbers(text: str) -> list[tuple[float, bool]]:
    """(value, is_percent) pairs from `text`, in appearance order.

    The single extraction point behind `numeric_match`; the documented rules
    (module docstring) live on the NUMBER_RE match plus the guards below.
    """
    text = str(text)
    extracted: list[tuple[float, bool]] = []
    for match in NUMBER_RE.finditer(text):
        raw = match.group("num")
        grouped = "," in raw
        decimal = "." in raw
        currency = match.group("currency") is not None
        word = match.group("word")
        letter = match.group("letter")
        pct = match.group("pct") is not None
        money = _money_shaped(grouped, decimal, currency, pct)
        value = float(raw.replace(",", ""))
        if letter:
            if money:  # $3M, 0.5M, 1,234K — money context, trust the scale
                value *= SCALE_LETTERS[letter.upper()]
            else:  # bare `3M`/`4K` glue: an identifier, not a numeric claim (documented)
                continue
        elif word:
            value *= SCALE_WORDS[word.upper()]
        elif not (word or money):
            if match.start("num") > 0 and text[match.start("num") - 1].isalpha():
                continue  # bare number glued to a letter: Q2, FY2022, MMM26 (documented)
            if YEAR_MIN <= value <= YEAR_MAX:
                continue  # bare integer in the year range: presumed a date (documented)
        negative = bool(
            match.group("minus")
            or match.group("minus2")
            or (match.group("neg") and money and _closes_paren(text, match.end()))
        )
        extracted.append((-value if negative else value, pct))
    return extracted


def numeric_match(answer: str, gold: str, tolerance: float) -> bool | None:
    """The numeric verdict for one row: True / False under relative tolerance,
    or None when NOT APPLICABLE (`n-a`).

    - `tolerance` is a FRACTION of the gold value (0.01 = 1%), boundary
      INCLUSIVE: the comparison is `|answer − gold| <= tolerance × |gold|` and a
      gold of zero matches only an exact zero.
    - Multi-number rule: at least one gold number matching some answer number
      returns True (a gold answer may carry several metrics).
    - None (n-a): the answer IS the insufficiency escape (the numeric capability
      was not exercised), or the gold answer carries no number at all.
    - False when the gold has numbers but the answer states none (and did not
      take the escape path): a numeric gold left unstated is a miss.
    - Answer-side `[n]` citation markers are stripped before extraction: they
      are mechanical references, never numeric claims.
    """
    if prompts.is_insufficient(str(answer)):
        return None  # insufficiency escape: n-a, the numeric capability was not exercised
    gold_numbers = extract_numbers(gold)
    if not gold_numbers:
        return None  # nothing numeric in the gold to verify against
    answer_numbers = extract_numbers(prompts.CITATION_MARKERS.sub(" ", str(answer)))
    if not answer_numbers:
        return False  # numeric gold, non-insufficient answer, no number stated → fail
    for gold_value, gold_pct in gold_numbers:
        for answer_value, answer_pct in answer_numbers:
            if _within_tolerance(answer_value, answer_pct, gold_value, gold_pct, tolerance):
                return True
    return False


def _within_tolerance(
    answer_value: float, answer_pct: bool, gold_value: float, gold_pct: bool, tolerance: float
) -> bool:
    """One number pair under the relative tolerance (boundary inclusive).

    Percent ↔ plain cross-normalization: the PLAIN face value × 100 is compared
    against the percent face value (0.051 plain ≡ 5.1% flagged) — never plain
    against the percent face without the ×100 bridge.
    """
    left, right = answer_value, gold_value
    if answer_pct and not gold_pct:
        right *= 100.0  # gold is plain: x100 to meet the answer's percent face
    elif gold_pct and not answer_pct:
        left *= 100.0  # answer is plain: x100 to meet the gold's percent face
    if right == 0.0:
        return left == 0.0
    return abs(left - right) <= tolerance * abs(right)


# --- page metrics: gold pages, served mapping, the row scorer ------------------


def gold_pages(question: Mapping[str, Any]) -> list[int]:
    """The Question's gold pages (0-indexed), ascending, deduplicated, from its Evidence."""
    return sorted({int(entry["evidence_page_num"]) for entry in question["evidence"]})


def served_gold_pages(question: Mapping[str, Any], *, offset: int) -> list[int]:
    """The gold pages mapped into served-page space: served = gold + offset (config)."""
    return [page_offset.served_page(page, offset) for page in gold_pages(question)]


def _gold_docs(question: Mapping[str, Any]) -> set[str]:
    """The Question's gold Filing identity (doc_name; Evidence matches it 1:1)."""
    docs = {str(question["doc_name"])}
    docs.update(str(entry["doc_name"]) for entry in question["evidence"])
    return docs


def _doc_page(item: Any) -> tuple[str, int]:
    """(doc_name, served page) of a retrieved item — a Chunk or a source dict."""
    if isinstance(item, Mapping):
        return str(item.get("doc_name")), int(item.get("page") or 0)
    return str(item.doc_name), int(item.page)


def score_row(
    retrieved: Sequence[Any], question: Mapping[str, Any], *, offset: int
) -> dict[str, Any]:
    """The metric row for one ranked retrieval list against one Question.

    `retrieved` is the pipeline's ranked list (rank order kept); `offset` comes
    from the config's `gold_page_offset` — consumed, never hardcoded. Returns:

    - `filing_hit`: the gold Filing appears among the retrieved docs.
    - `any_gold_page_hit`: some retrieved Chunk sits on a mapped gold page of
      the gold Filing ("any gold page" served-page hit@k).
    - `all_gold_pages_hit`: every mapped gold page is retrieved somewhere in
      the list ("all gold pages" served-page hit@k — coverage, rank-blind).
    - `page_mrr`: 1 / rank of the FIRST retrieved Chunk on a mapped gold page
      of the gold Filing, or None when none is (page-level MRR, positional:
      overlapping page hits never inflate it).
    """
    docs = _gold_docs(question)
    pages = set(served_gold_pages(question, offset=offset))
    filing_hit = False
    any_hit = False
    mrr: float | None = None
    covered_pages: set[int] = set()
    for rank, item in enumerate(retrieved, start=1):
        doc_name, page = _doc_page(item)
        on_gold_doc = doc_name in docs
        if on_gold_doc:
            filing_hit = True
            covered_pages.add(page)
            if page in pages:
                any_hit = True
                if mrr is None:
                    mrr = 1.0 / rank
    return {
        "filing_hit": filing_hit,
        "any_gold_page_hit": any_hit,
        "all_gold_pages_hit": bool(pages) and pages.issubset(covered_pages),
        "page_mrr": mrr,
    }


# --- CSV contract ----------------------------------------------------------

# The spec's column contract, ordered as specced, plus named trace columns
# (the contract columns must stay present AND in contract order — extras are
# allowed between/before, the tests assert the contract subsequence).
CSV_COLUMNS = (
    "financebench_id",
    "mode",
    "config",
    "question",  # contract: Question
    "type",  # contract: type
    "gold_doc",  # contract: gold doc
    "gold_pages",  # contract: gold pages (0-indexed, ;-joined)
    "gold_served_pages",  # trace: the mapped served pages (offset-consumed)
    "retrieved_docs",  # contract: retrieved docs (rank order, ;-joined, dupes kept)
    "retrieved_pages",  # contract: retrieved pages (rank order: `doc:page` ;-joined)
    "filing_hit",  # contract: hits
    "any_gold_page_hit",
    "all_gold_pages_hit",
    "page_mrr",
    "insufficient",  # trace: the answer's insufficiency escape
    "answer",  # contract: answer
    "gold_answer",  # contract: gold answer
    "numeric_match",  # contract: numeric match (true/false/n-a)
)


def _join(values: Iterable[Any]) -> str:
    return ";".join(str(value) for value in values)


def _flag(value: bool) -> str:
    return "true" if value else "false"


def csv_row(
    question: Mapping[str, Any],
    answer: Answer,
    scores: Mapping[str, Any],
    numeric: bool | None,
    *,
    offset: int,
) -> dict[str, str]:
    """One CSV row honoring the full column contract (ordered) plus trace columns."""
    docs_pages = [_doc_page(source) for source in answer.sources]
    return {
        "financebench_id": str(question["financebench_id"]),
        "mode": str(answer.mode),
        "config": str(answer.config),
        "question": str(question["question"]),
        "type": str(question["question_type"]),
        "gold_doc": str(question["doc_name"]),
        "gold_pages": _join(gold_pages(question)),
        "gold_served_pages": _join(served_gold_pages(question, offset=offset)),
        "retrieved_docs": _join(doc for doc, _ in docs_pages),
        "retrieved_pages": _join(f"{doc}:{page}" for doc, page in docs_pages),
        "filing_hit": _flag(scores["filing_hit"]),
        "any_gold_page_hit": _flag(scores["any_gold_page_hit"]),
        "all_gold_pages_hit": _flag(scores["all_gold_pages_hit"]),
        "page_mrr": "" if scores["page_mrr"] is None else f"{scores['page_mrr']:.4f}",
        "insufficient": _flag(answer.insufficient),
        "answer": str(answer.answer),
        "gold_answer": str(question["answer"]),
        "numeric_match": NA if numeric is None else _flag(numeric),
    }


# --- selection: deterministic ids in play ------------------------------------


def load_ids(path: Path | str) -> list[str]:
    """The ids file: one financebench_id per line; `#` comments and blanks skipped,
    duplicates dropped (first occurrence order kept)."""
    ids: list[str] = []
    seen: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in seen:
            seen.add(line)
            ids.append(line)
    return ids


def select_identities(
    questions: Sequence[Mapping[str, Any]],
    *,
    ids_file: Path | str | None = None,
    limit: int | None = None,
) -> tuple[list[str], dict[str, Mapping[str, Any]]]:
    """(ids in play, records by id) — deterministic and seed-stable.

    Ids-file order wins when given (future days add ids without overlap, and a
    `--limit` trims the HEAD of that stable order); without a file the eval-set
    file order is the order. No randomization, no "first N of a reshuffle" —
    the same inputs always yield the same ids. Unknown ids and non-positive
    limits are errors, never silently tolerated.
    """
    by_id = {str(question["financebench_id"]): question for question in questions}
    if ids_file is not None:
        source_ids = load_ids(ids_file)
    else:
        source_ids = [str(question["financebench_id"]) for question in questions]
    ordered: list[str] = []
    seen: set[str] = set()
    for fid in source_ids:
        if fid not in by_id:
            raise ValueError(f"eval ids file names an id absent from the eval set: {fid}")
        if fid not in seen:
            seen.add(fid)
            ordered.append(fid)
    if limit is not None:
        if int(limit) < 1:
            raise ValueError(f"eval limit must be >= 1, got {limit}")
        ordered = ordered[: int(limit)]
    return ordered, by_id


# --- summary: type-broken aggregates -----------------------------------------


def _rate(rows: Sequence[Mapping[str, Any]], column: str, value: str = "true") -> float | None:
    if not rows:
        return None
    matches = sum(1 for row in rows if row.get(column) == value)
    return matches / len(rows)


def _summary_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    mrrs = [
        float(str(row["page_mrr"]))
        for row in rows
        if str(row.get("page_mrr") or "").strip() not in ("", "None")
    ]
    numeric_na = sum(1 for row in rows if row.get("numeric_match") == NA)
    applicable = [row for row in rows if row.get("numeric_match") != NA]
    return {
        "questions": len(rows),
        "filing_hit": _rate(rows, "filing_hit"),
        "any_gold_page_hit": _rate(rows, "any_gold_page_hit"),
        "all_gold_pages_hit": _rate(rows, "all_gold_pages_hit"),
        "page_mrr": (sum(mrrs) / len(mrrs)) if mrrs else None,
        "page_mrr_ranked": len(mrrs),
        "numeric_match": _rate(applicable, "numeric_match"),
        "numeric_applicable": len(applicable),
        "numeric_na": numeric_na,
    }


def summarize(
    rows: Sequence[Mapping[str, Any]], *, config_name: str, mode: str, top_k: int
) -> dict[str, Any]:
    """The type-broken summary over CSV rows (plus the overall block).

    numeric_match rates run over APPLICABLE rows only (n-a excluded and
    counted); page_mrr runs over ranked rows only. Both report their coverage
    counts alongside, so a small sample never masquerades as a rate.
    """
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(row.get("type") or "")].append(row)
    return {
        "config": config_name,
        "mode": mode,
        "top_k": top_k,
        "rows": len(rows),
        "by_question_type": {
            question_type: _summary_block(type_rows)
            for question_type, type_rows in sorted(by_type.items())
        },
        "overall": _summary_block(rows),
    }


# --- CSV file helpers (append-only + resumable) --------------------------------


def read_csv_rows(csv_path: Path | str) -> list[dict[str, str]]:
    """The CSV's rows (empty list when the file does not exist yet)."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def scored_keys(csv_path: Path | str) -> set[tuple[str, str]]:
    """The (financebench_id, mode) keys already present in the results CSV."""
    return {
        (row["financebench_id"], row["mode"])
        for row in read_csv_rows(csv_path)
        if row.get("financebench_id")
    }


def append_row(csv_path: Path | str, row: Mapping[str, str]) -> None:
    """Append one row; the header is written only with the first row ever."""
    path = Path(csv_path)
    fresh_file = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=CSV_COLUMNS, extrasaction="raise")
        if fresh_file:
            writer.writeheader()
        writer.writerow(row)


# --- artifacts: manifest, summary file, baseline marker -----------------------


def _now(now: Callable[[], datetime] | None = None) -> str:
    stamp = (now or (lambda: datetime.now(timezone.utc)))()
    return stamp.isoformat(timespec="seconds")





def write_manifest(
    manifest_path: Path | str,
    *,
    record: Mapping[str, Any],
    base: Mapping[str, Any],
) -> None:
    """Append one run record to the per-(config, mode) manifest (cumulative)."""
    path = Path(manifest_path)
    data = dict(base)
    runs: list[Any] = []
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        runs = list(existing.get("runs") or [])
        data.update({key: existing[key] for key in existing if key != "runs"})
    runs.append(dict(record))
    data["runs"] = runs
    reporting.write_json(path, data)


def _artifact_path(results_dir: Path, name: Path | str) -> str:
    """The recorded artifact path, forward-slashed so the marker travels across OSes."""
    return str(results_dir / name).replace("\\", "/")


def write_baseline(
    results_dir: Path | str,
    *,
    config_name: str,
    mode: str,
    summary: Mapping[str, Any],
    models: Mapping[str, str],
    top_k: int,
    question_ids: Sequence[str],
    now: Callable[[], datetime] | None = None,
) -> Path:
    """Mark the named run's artifacts as THE official baseline-to-beat.

    `results/eval/baseline.json` is durable and self-describing: the WHOLE
    artifact family's paths (the append-only ledger CSV, the judge file, the
    derived report, BOTH summary surfaces, and the run manifest — each forward-
    slashed so the marker travels across OSes), the config name, the models,
    the Question ids, and a metrics snapshot at marking time — the
    deterministic overall block verbatim plus the Answer Verdict `judge.overall`
    block verbatim (the three verdict counts, the n-a count, and Accuracy /
    Refusal rate / Incorrect rate with their judged counts). A round that ran
    `--judge none` records the block with zero counts and every rate `null`,
    never a fake value. The naming conventions are the artifact modules' own
    (`<config>_<mode>` family). Later runs supersede it by writing a new
    baseline.json (this module just makes the marker possible, never automatic).
    """
    results_dir = Path(results_dir)
    judged_overall = (summary.get("judge") or {}).get("overall")
    if judged_overall is None:
        # --judge none: the names are present, the absent numbers are marked
        # absent (zero counts, null rates) rather than faked.
        judged_overall = judge_block((), ())["overall"]
    payload = {
        "baseline": True,
        "marked_at": _now(now),
        "config": config_name,
        "mode": mode,
        "top_k": top_k,
        "models": dict(models),
        "csv": _artifact_path(results_dir, f"{config_name}_{mode}.csv"),
        "judge_csv": _artifact_path(results_dir, f"{config_name}_{mode}_judge.csv"),
        "report": _artifact_path(results_dir, f"{config_name}_{mode}_report.csv"),
        "summary": _artifact_path(
            results_dir, summary_json_path(results_dir, config_name, mode)
        ),
        "summary_csv": _artifact_path(
            results_dir, summary_csv_path(results_dir, config_name, mode)
        ),
        "manifest": _artifact_path(results_dir, f"{config_name}_{mode}_manifest.json"),
        "question_ids": list(question_ids),
        "metrics": {
            **(summary.get("overall") or {}),
            "judge": judged_overall,
        },
        "note": (
            "official baseline-to-beat (spec user story 25); a later run "
            "supersedes it by writing a new baseline.json"
        ),
    }
    path = results_dir / BASELINE_FILE
    reporting.write_json(path, payload)
    return path


def _assert_baseline_ready(run: Mapping[str, Any], summary: Mapping[str, Any]) -> None:
    """Refuse to make a PARTIAL round THE Baseline.

    Marking is an explicit operator action on a completed run. A stopped answer
    pass, a stopped judged pass (daily quota or transport), or a completed pass
    that still left rows without a verdict (judge errors, empty text) is not a
    bar the next config can be compared against: the numbers are honest but
    incomplete. `--judge none` stays markable — a completed deterministic round
    is exactly what its marker records, with zero counts and null rates.
    """
    answer_stop = (run.get("stop") or {}).get("reason")
    if answer_stop != "completed":
        raise ValueError(
            "cannot mark the Baseline from a partial round: the answer pass "
            f"stopped ({answer_stop}); rerun it to completion first"
        )
    judged = run.get("judge")
    if judged is None:
        return  # --judge none: a completed deterministic round is markable
    judged_stop = (judged.get("stop") or {}).get("reason")
    if judged_stop != "completed":
        raise ValueError(
            "cannot mark the Baseline from a partial judged round: the verdict "
            f"pass stopped ({judged_stop}); resume the same command first"
        )
    overall = (summary.get("judge") or {}).get("overall") or {}
    missing = int((overall.get("answer_verdict") or {}).get("na") or 0)
    if missing:
        raise ValueError(
            f"cannot mark the Baseline while {missing} judged rows have no verdict "
            "(judge errors or empty text); repair or rerun those rows first"
        )


# --- the runner ---------------------------------------------------------------


def run_eval(
    config: Mapping[str, Any],
    *,
    modes: Sequence[str] = ("dense",),
    eval_set_path: Path | str = EVAL_SET_PATH,
    ids_file: Path | str | None = None,
    limit: int | None = None,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    answer: Callable[..., Answer] | None = None,
    retriever: Any | None = None,
    mark_baseline: bool = False,
    now: Callable[[], datetime] | None = None,
    judge: str = "both",
    judge_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Run the eval set (or the selected ids) per mode; write artifacts; return outcomes.

    Per mode: take the resume state from the existing CSV, skip rows already
    scored for the same `(financebench_id, mode)` key, answer + score + append
    the rest, then write the summary and manifest beside the CSV. A
    daily-quota 429 stops the run cleanly (keep rows, print + record the
    resume note); any other transport error that escapes the adapters' backoff
    also stops the run with `stop.reason = 'transport-error'` (the CLI maps it
    to a non-zero exit). Oracle calls go through the `answer` seam — the
    pipeline's `answer` by default; tests inject fakes. The retriever is built
    once from config for the live path (one embedder, one cache) and injected
    into every call.

    The judged pass is the runner's BUILT-IN rail: `judge` selects which modes
    get it (`none`|`dense`|`hybrid`|`both`, default `both` — the CLI's `--judge`
    choices), each pass runs `rag_core.judging.run_judge` over that mode's
    completed ledger. The pass is CSV-in / verdicts-out: it needs no retriever,
    no embed cache, and no Qdrant, judging the stored answer against the gold
    answer with Citation markers removed (no retrieved contexts, no Question
    type). Verdicts append to the per-(config, mode) judge file resumed by
    `(financebench_id, mode)`; the pass record (exact judge-call counts,
    remaining ids on a stop, the judge-file path) lands in the judged manifest
    and on the run outcome under `runs[i]["judge"]`. A judged daily-quota 429
    stops cleanly (the CLI exits 0); transport failures stop loudly. The judged
    passes run AFTER every answer pass (two answer passes then two judged
    passes for `--mode both`), and the baseline is marked last when asked. Every
    mode's derived report CSV rewrites fresh after its passes (judged cells
    `n-a` where the mode's judge file has no verdict — so a `--judge none`
    round still writes the report deterministic-only), and the report path
    rides the run record under `runs[i]["report"]`.
    """
    judged_wants = JUDGED_MODES.get(judge)
    if judged_wants is None:
        raise ValueError(
            f"judge must be one of {', '.join(JUDGE_CHOICES)}, got {judge!r}"
        )
    questions = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
    ids, by_id = select_identities(questions, ids_file=ids_file, limit=limit)
    offset = int(config["gold_page_offset"])
    tolerance = float(config["numeric_tolerance"])
    retrieval_block = config.get("retrieval") or {}
    top_k = int(retrieval_block.get("top_k") or DEFAULT_TOP_K)
    serving_block = (config.get("serving") or {}).get("llm") or {}
    models = {
        "llm": str(serving_block.get("model") or ""),
        "embeddings": str(config["embeddings"]["model"]),
    }
    results_dir = Path(results_dir)
    answer_func = answer if answer is not None else pipeline_answer
    engine = retriever
    if engine is None and answer_func is pipeline_answer:
        from rag_core import retrieval as retrieval_module

        engine = retrieval_module.retriever_from_config(config)

    outcomes = [
        _run_mode(
            config,
            mode=mode,
            ids=ids,
            by_id=by_id,
            offset=offset,
            tolerance=tolerance,
            top_k=top_k,
            models=models,
            results_dir=results_dir,
            eval_set_path=str(Path(eval_set_path)),
            ids_file=None if ids_file is None else str(Path(ids_file)),
            answer_func=answer_func,
            engine=engine,
            now=now,
        )
        for mode in modes
    ]
    if judged_wants:
        # The judged rail per (answer pass → judged pass) mode order: every
        # answer pass first (modes in `--mode` order), then each selected AND
        # answered mode's judged pass — dense before hybrid — so a round's
        # answering budget is spent before its judging budget.
        from rag_core import judging

        for mode, outcome in zip(modes, outcomes):
            if mode in judged_wants:
                outcome["judge"] = judging.run_judge(
                    config,
                    mode=mode,
                    ids=ids,
                    results_dir=results_dir,
                    judge_factory=judge_factory,
                    now=now,
                )
    # The per-(config, mode) REPORT CSV rewrites fresh after each mode's passes
    # within this invocation, joined from the append-only sources (ledger +
    # judge sidecar) and recorded beside csv/summary: judged rounds carry their
    # verdicts, `--judge none` and mid-staging rounds read `n-a` in the judged
    # cells. Never a source of truth, never appended to (rag_core.reporting).
    for outcome in outcomes:
        outcome["report"] = str(
            reporting.write_report(
                results_dir, config_name=str(config.name), mode=str(outcome["mode"])
            )
        )
    if mark_baseline:
        primary = outcomes[0]
        summary_path = Path(primary["summary_path"])
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _assert_baseline_ready(primary, summary)
        write_baseline(
            results_dir,
            config_name=str(config.name),
            mode=primary["mode"],
            summary=summary,
            models=models,
            top_k=top_k,
            question_ids=primary["ids_in_play"],
            now=now,
        )
    return {
        "config": str(config.name),
        "models": models,
        "ids": ids,
        "results_dir": str(results_dir),
        "runs": outcomes,
    }


def _run_mode(
    config: Mapping[str, Any],
    *,
    mode: str,
    ids: Sequence[str],
    by_id: Mapping[str, Mapping[str, Any]],
    offset: int,
    tolerance: float,
    top_k: int,
    models: Mapping[str, str],
    results_dir: Path,
    eval_set_path: str,
    ids_file: str | None,
    answer_func: Callable[..., Answer],
    engine: Any | None,
    now: Callable[[], datetime] | None,
) -> dict[str, Any]:
    """One mode's append-only pass: skip scored keys, answer + score + append the rest."""
    csv_path = results_dir / f"{config.name}_{mode}.csv"
    existing = scored_keys(csv_path)
    todo = [fid for fid in ids if (fid, mode) not in existing]
    skipped = len(ids) - len(todo)
    print(
        f"== eval run — config={config.name} | mode={mode} | ids in play: {len(ids)} "
        f"(previously scored: {skipped}; to answer: {len(todo)}) =="
    )

    embedder_introspection = hasattr(getattr(engine, "embedder", None), "last_cache_hits")
    fresh_embeds = 0
    cache_hits = 0
    chats = 0
    rows_written = 0
    stop: dict[str, str] = {"reason": "completed", "detail": ""}
    remaining: list[str] = []
    for position, fid in enumerate(todo, start=1):
        question = by_id[fid]
        try:
            answer_obj = answer_func(
                str(question["question"]), config, mode=mode, retriever=engine
            )
        except TransportError as error:
            daily = error.status == 429 and "per-day" in error.detail
            stop = {
                "reason": "daily-quota-429" if daily else "transport-error",
                "detail": str(error)[:400],
            }
            remaining = todo[position - 1 :]  # this question and onward remain for a rerun
            break
        if embedder_introspection:
            hits = int(getattr(engine.embedder, "last_cache_hits", 0) or 0)
            cache_hits += hits
            fresh_embeds += max(0, 1 - hits)
        else:
            fresh_embeds += 1  # lower bound: every answered question paid one embed
        if answer_obj.sources:
            chats += 1
        scores = score_row(answer_obj.sources, question, offset=offset)
        numeric = numeric_match(answer_obj.answer, str(question["answer"]), tolerance)
        append_row(csv_path, csv_row(question, answer_obj, scores, numeric, offset=offset))
        rows_written += 1
        mrr_text = "-" if scores["page_mrr"] is None else f"{scores['page_mrr']:.4f}"
        sentence_case = NA if numeric is None else ("true" if numeric else "false")
        print(
            f"[{position:>2}/{len(todo)}] {fid} | {question['doc_name']} | "
            f"filing {'Y' if scores['filing_hit'] else '-'} | "
            f"any {'Y' if scores['any_gold_page_hit'] else '-'} | "
            f"all {'Y' if scores['all_gold_pages_hit'] else '-'} | mrr {mrr_text} "
            f"| numeric {sentence_case}"
            + (" | insufficient" if answer_obj.insufficient else "")
        )

    rows = read_csv_rows(csv_path)
    summary = summarize(rows, config_name=str(config.name), mode=mode, top_k=top_k)
    summary_path = summary_json_path(results_dir, str(config.name), mode)
    reporting.write_json(summary_path, summary)
    # the human summary CSV rides the SAME summary dict (ticket 04): both
    # summary surfaces never drift apart
    summary_csv = write_summary_csv(
        summary_csv_path(results_dir, str(config.name), mode), summary
    )
    record = {
        "date": _now(now),
        "config": str(config.name),
        "mode": mode,
        "eval_set_path": eval_set_path,
        "ids_file": ids_file,
        "ids_in_play": list(ids),
        "top_k": top_k,
        "gold_page_offset": offset,
        "numeric_tolerance": tolerance,
        "models": dict(models),
        "request_counts": {
            "chats": chats,
            "query_embeds_fresh": fresh_embeds,
            "query_embeds_cache_hits": cache_hits,
            "retries": "not instrumented (request-count figures are lower bounds)",
        },
        "rows_written": rows_written,
        "rows_already_scored": skipped,
        "csv_rows_total": len(rows),
        "stop": stop,
        "remaining_ids": remaining,
        "csv": str(csv_path),
        "summary": str(summary_path),
        "summary_csv": str(summary_csv),
    }
    manifest_path = results_dir / f"{config.name}_{mode}_manifest.json"
    write_manifest(
        manifest_path,
        record=record,
        base={
            "config": str(config.name),
            "mode": mode,
            "models": dict(models),
            "eval_set_path": eval_set_path,
            "resume_key": "(financebench_id, mode)",
        },
    )
    print(format_summary(summary))
    if stop["reason"] == "daily-quota-429":
        print(
            f"STOP: daily quota reached — {len(todo) - len(remaining)} of {len(todo)} "
            f"answered this pass; {len(remaining)} remain. Rerun the same command to "
            "resume: the CSV is append-only and scored rows are skipped."
        )
    elif stop["reason"] == "transport-error":
        print(
            f"STOP: transport error after {rows_written} rows — {len(remaining)} remain; "
            "completed rows are kept, rerun the same command to resume."
        )
    else:
        print(
            f"done — {rows_written} rows written, {skipped} skipped as already scored "
            f"(key: financebench_id + mode)."
        )
    return {**record, "summary_path": str(summary_path), "manifest": str(manifest_path)}
