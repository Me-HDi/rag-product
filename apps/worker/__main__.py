"""`python -m apps.worker` — corpus management: select, parse, ingest, alias and digest.

`select` fetches the two FinanceBench question-data JSONLs into git-ignored `data/`
(only missing files), derives the greedy 20-Filing doc-selection list, and writes the
`configs/docs_20.txt` and `data/eval_set.json` artifacts, printing the covered-Question
count. `parse` is the ingest prerequisite (ticket 03) over that playlist: fetch each
listed Filing PDF (idempotent, missing-only), parse it through the parse cache (parse
at most once across runs — cache hits show as `cached: true` in the parse stage logs),
chunk it with the HybridChunker tokenized against the ACTIVE embedding model, and
write the demo artifacts under `results/parse-chunk/`. `digest` is the ticket-05
gold-page-offset probe: a deterministic sample of 10 Questions printed gold-evidence
beside the parsed text of the candidate served pages, carrying the explicit offset
verdict — page metrics stay gated until a human confirms it. `ingest`/`alias`
(stubs for now) are filled by the store/ingest ticket.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from rag_core import chunking, data, page_offset, parsing, selection
from rag_core.config import load_config
from rag_core.logging_setup import configure_run_logging, log_stage

DOC_SELECTION_LIST = selection.DOC_SELECTION_LIST  # configs/docs_20.txt: the playlist
RESULTS_DIR = Path("results/parse-chunk")  # run artifacts, results-dir convention

# The sample dump's Filing: deterministic by choice. AMD_2022_10K sits at playlist spot
# 3 — inside the `--limit 10` runs this milestone — so the demo run itself produces the
# sample (the earlier 3M_2023Q2_10Q pin sits at spot 17, outside the 10, and would have
# been skipped by the very run the sample documents).
SAMPLE_DOC_NAME = "AMD_2022_10K"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.worker",
        description="Manage the milestone corpus: fetch question data, derive the "
        "doc-selection list, parse+chunk Filings, ingest and control the docs_active alias.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="Fetch question data, derive the doc-selection list.")
    select.add_argument(
        "--config", default="default", help="Named config layered over the base config."
    )
    parse_cmd = sub.add_parser(
        "parse",
        help="Fetch Filings' PDFs (missing-only), parse them through the parse cache and "
        "chunk them for the active embedding model; write demo artifacts.",
        description="Fetch each Filing PDF listed in the doc-selection list (missing only), "
        "parse it through the parse cache, and build the payload Chunks with Docling's "
        "HybridChunker tokenized against the active embedding model. Demo artifacts land "
        "under results/parse-chunk/ (chunk_report.csv, sample_<doc>.json, stage logs).",
    )
    parse_cmd.add_argument(
        "--config", default="default", help="Named config layered over the base config."
    )
    parse_cmd.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Parse+chunk only the FIRST N Filings of the doc-selection list, in playlist "
        "order (the full list by default; first-N semantics as documented for eval runs).",
    )
    ingest = sub.add_parser(
        "ingest", help="Parse, chunk and embed the Filings; replace stale points."
    )
    ingest.add_argument("--config", default=None, help="Named config layered over the base config.")
    alias = sub.add_parser("alias", help="Switch the docs_active alias without re-ingesting.")
    alias.add_argument("--config", default=None, help="Named config layered over the base config.")
    digest = sub.add_parser(
        "digest",
        help="Gold-page-offset probe: gold evidence beside parsed pages for 10 Questions.",
        description="The page-metric gating probe (ticket 05): a deterministic sample of "
        "10 Questions (cached pool sorted by financebench_id, strided evenly, guaranteed "
        "to include a gold-page-0 Question) printed with the gold evidence passage "
        "directly beside the parsed text of the candidate served pages N=gold+offset and "
        "N+1, plus the normalized-match verdict per Question and overall. Artifacts: "
        "results/page-offset/digest.md (committed) + stage logs. NO offset is ever "
        "auto-switched here — the verdict is for a human to confirm.",
    )
    digest.add_argument(
        "--config", default="default", help="Named config layered over the base config."
    )
    digest.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="How many Questions the digest samples (default 10, per the ticket).",
    )
    digest.add_argument(
        "--results-dir",
        default="results/page-offset",
        help="Where digest.md and the stage logs land.",
    )
    return parser


def run_select(args: argparse.Namespace) -> int:
    """Fetch → derive → write artifacts → stage-log; prints the covered-Question count."""
    started = time.perf_counter()
    fetched = data.fetch_missing()
    log_stage(
        "fetch",
        (time.perf_counter() - started) * 1000,
        config=args.config,
        fetched=fetched,
        already_present=[name for name in data.DOWNLOADS if name not in fetched],
    )

    questions = data.load_jsonl(data.DATA_DIR / data.QUESTIONS_FILE)

    started = time.perf_counter()
    doc_selection = selection.greedy_selection(questions)
    covered = selection.covered_questions(questions, doc_selection)
    selection.write_docs_list(selection.DOC_SELECTION_LIST, doc_selection)
    selection.write_eval_set(selection.EVAL_SET_PATH, covered)
    log_stage(
        "select",
        (time.perf_counter() - started) * 1000,
        config=args.config,
        picks=doc_selection,
        covered=len(covered),
        total=len(questions),
        docs_list=str(selection.DOC_SELECTION_LIST),
        eval_set=str(selection.EVAL_SET_PATH),
    )

    print(f"covered {len(covered)}/{len(questions)}")
    return 0

def doc_names_playlist() -> list[str]:
    """The doc-selection list as read: one doc_name per line, in pick order (Filenames)."""
    lines = DOC_SELECTION_LIST.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def run_parse(args: argparse.Namespace) -> int:
    """fetch → parse (cache) → chunk for every Filing on the doc-selection list."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_run_logging(RESULTS_DIR / "stage_logs.jsonl")
    config = load_config(args.config)

    playlist = doc_names_playlist()
    if args.limit is not None:  # --limit N: the FIRST N entries, playlist order intact
        playlist = playlist[: args.limit]

    started = time.perf_counter()
    fetch_report = parsing.fetch_pdfs(playlist)
    log_stage(
        "fetch",
        (time.perf_counter() - started) * 1000,
        config=args.config,
        filings=len(playlist),
        fetched=fetch_report.fetched,
        already_present=fetch_report.already_present,
        missing_doc_link=fetch_report.missing_doc_link,
        fetch_errors=fetch_report.errors,
    )

    embedding_model = config["embeddings"]["model"]
    rows: list[dict] = []
    sample_parsed: parsing.ParsedFiling | None = None
    sample_chunks: list | None = None
    for doc_name in playlist:
        try:
            parsed = parsing.parse_filing(  # emits the `parse` stage log itself
                doc_name, parsing_config=config.get("parsing")
            )
        except Exception as error:  # one flaky Filing must not kill the playlist
            log_stage("parse", 0.0, doc_name=doc_name, error=f"{type(error).__name__}: {error}")
            continue
        chunks = chunking.build_chunks(parsed, embedding_tokenizer=str(embedding_model))
        rows.append(filing_row(parsed, chunks))
        if sample_parsed is None or doc_name == SAMPLE_DOC_NAME:
            # the designed sample wins once its Filing parses (see SAMPLE_DOC_NAME); a
            # failing sample Filing leaves the first success in place
            sample_parsed, sample_chunks = parsed, chunks

    write_chunk_report(RESULTS_DIR / "chunk_report.csv", rows)
    if sample_parsed is not None and sample_chunks is not None:
        # identity straight from the PDF file and the installed docling — valid on cache
        # hits too, where the ParsedFiling carries None for both fields
        sample_pdf = parsing.pdf_path(sample_parsed.doc_name)
        write_sample_chunk(
            RESULTS_DIR / f"sample_{sample_parsed.doc_name}.json",
            sample_parsed,
            sample_chunks,
            pdf_sha256=parsing.file_sha256(sample_pdf),
            docling_version=parsing.docling_version(),
        )

    total_chunks = sum(row["chunk_count"] for row in rows)
    print(f"parsed {len(rows)}/{len(playlist)} Filings, {total_chunks} chunks — {RESULTS_DIR}")
    return 0


def filing_row(parsed_result: parsing.ParsedFiling, chunks: list) -> dict:
    """A per-filing row: chunk counts plus the six-field payload breakdown.

    The breakdown doubles as the payload-contract artifact: each `*_ok` column counts
    chunks carrying that field well-formed, so a full report shows chunks == *_ok
    everywhere (the acceptance checks the payload without reading any chunk by hand).
    """
    return {
        "doc_name": parsed_result.doc_name,
        "page_count": parsed_result.page_count,
        "chunk_count": len(chunks),
        "sections": len({chunk.section_path[0] for chunk in chunks if chunk.section_path}),
        "cached": parsed_result.cached,
        "doc_id_ok": sum(1 for chunk in chunks if chunk.doc_id),
        "doc_name_ok": sum(1 for chunk in chunks if chunk.doc_name),
        "page_ok": sum(
            1 for chunk in chunks if 1 <= chunk.page <= parsed_result.page_count
        ),
        "section_path_ok": sum(
            1 for chunk in chunks if isinstance(chunk.section_path, list)
        ),
        "chunk_hash_ok": sum(1 for chunk in chunks if len(chunk.chunk_hash) == 64),
        "text_ok": sum(1 for chunk in chunks if chunk.text),
    }


def write_chunk_report(path: Path, rows: list[dict]) -> None:
    """chunk_report.csv: per-filing chunk counts + payload fields breakdown."""
    field_names = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(rows)


def write_sample_chunk(
    path: Path,
    sample_parsed: parsing.ParsedFiling,
    sample_chunks: list,
    *,
    pdf_sha256: str | None,
    docling_version: str | None,
) -> None:
    """sample_<doc>.json: one full Chunk next to its provenance and parsed page text."""
    if not sample_chunks:
        log_stage("sample", 0.0, doc_name=sample_parsed.doc_name, error="no chunks")
        return
    chunk = next(
        (candidate for candidate in sample_chunks if candidate.section_path), sample_chunks[0]
    )
    payload = {
        "doc_name": chunk.doc_name,
        "doc_id": chunk.doc_id,
        "served_page": {"page": chunk.page, "page_count": sample_parsed.page_count},
        "section_path": chunk.section_path,
        "chunk_hash": chunk.chunk_hash,
        "point_id": chunking.point_id(chunk.doc_id, chunk.chunk_hash),
        "text": chunk.text,
        "page_text": parsing.page_text(sample_parsed, chunk.page),
        "pdf_file": str(parsing.pdf_path(sample_parsed.doc_name)),
        "pdf_sha256": pdf_sha256,
        "docling_version": docling_version,
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def run_digest(args: argparse.Namespace) -> int:
    """The gold-page-offset probe (ticket 05): sample → parse (cache) → verdicts.

    Pure probe logic lives in `rag_core.page_offset` (mapping, sample rule,
    matching, block rendering); this wiring loads the eval set, resolves the
    cached pool, pulls each needed Filing through the parse cache (cache hits =>
    `cached: true` in the `parse` stage logs — the probe validates cache +
    provenance per the spec), renders `results/page-offset/digest.md`, stage-logs
    per-Question `digest` records, and prints the compact verdict table. The
    config's `gold_page_offset` is READ here, never written back: a contradictory
    verdict is reported for human confirmation, not auto-fixed.
    """
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    # the verdict line carries non-ASCII marks (✓): a cp1252 Windows console must not
    # crash the probe over its own code page
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    configure_run_logging(results_dir / "stage_logs.jsonl")
    config = load_config(args.config)
    offset = int(config["gold_page_offset"])

    questions = json.loads(
        selection.EVAL_SET_PATH.read_text(encoding="utf-8")
    )
    cached = page_offset.cached_doc_names_for(
        {str(question["doc_name"]) for question in questions},
        cache_dir=parsing.PARSE_CACHE_DIR,
    )
    pool = [question for question in questions if str(question["doc_name"]) in cached]
    sample = page_offset.sample_digest_questions(
        questions, cached, sample_size=args.sample_size
    )
    page_zero_ids = [
        str(question["financebench_id"])
        for question in sample
        if page_offset.has_gold_page_zero(question)
    ]

    parsed_by_doc: dict[str, parsing.ParsedFiling] = {}
    for doc_name in sorted({str(question["doc_name"]) for question in sample}):
        parsed_by_doc[doc_name] = parsing.parse_filing(
            doc_name, parsing_config=config.get("parsing")
        )

    started = time.perf_counter()
    blocks: list[str] = []
    matches_by_question: dict[str, list[dict]] = {}
    for question in sample:
        parsed = parsed_by_doc[str(question["doc_name"])]
        page_texts = {
            page: parsing.page_text(parsed, page)
            for page in range(1, parsed.page_count + 1)
        }
        verdicts = page_offset.question_matches(question, offset=offset, page_texts=page_texts)
        matches_by_question[str(question["financebench_id"])] = verdicts
        blocks.append(
            page_offset.render_question_block(
                question, offset=offset, parsed_by_doc=parsed_by_doc, verdicts=verdicts
            )
        )
        log_stage(
            "digest",
            (time.perf_counter() - started) * 1000,
            financebench_id=question["financebench_id"],
            doc_name=question["doc_name"],
            gold_pages=[verdict["gold_page"] for verdict in verdicts],
            mapped_served_pages=[verdict["served_page"] for verdict in verdicts],
            match=[verdict["match"] for verdict in verdicts],
            cached=parsed.cached,
        )

    verdict = page_offset.overall_verdict(matches_by_question)
    digest_path = results_dir / "digest.md"
    write_digest_md(
        digest_path,
        config_name=config.name,
        offset=offset,
        pool_size=len(pool),
        sample_size=args.sample_size,
        page_zero_ids=page_zero_ids,
        questions=sample,
        blocks=blocks,
        matches_by_question=matches_by_question,
        verdict=verdict,
    )
    log_stage(
        "digest_verdict",
        (time.perf_counter() - started) * 1000,
        config=config.name,
        offset=offset,
        pool_size=len(pool),
        cached_filings=len(cached),
        sample=len(sample),
        page_zero_question_ids=page_zero_ids,
        verdict=verdict,
        contradicted=[
            question_id
            for question_id, verdicts in sorted(matches_by_question.items())
            if any(v["match"] != "N" for v in verdicts)
        ],
    )
    print_digest_summary(sample, matches_by_question, verdict, results_dir)
    return 0


def write_digest_md(
    path: Path,
    *,
    config_name: str,
    offset: int,
    pool_size: int,
    sample_size: int,
    page_zero_ids: list[str],
    questions: Sequence,
    blocks: Sequence[str],
    matches_by_question: dict[str, list[dict]],
    verdict: str,
) -> None:
    header = [
        "# Gold-page-offset digest",
        "",
        f"- config: `{config_name}` — `gold_page_offset = {offset}` under probe",
        f"- pool: {pool_size} Questions whose Filing has a parse-cache entry "
        "(from data/eval_set.json); sample: first strides of the pool sorted by "
        f"financebench_id, {sample_size} Questions (golden stride indices are unit-tested)",
        "- sample rules: cached pool sorted by financebench_id, strided evenly; at least "
        "one gold-page-0 Question guaranteed (the first sorted page-0 Question backfills "
        "the last stride pick when the stride missed it)",
        "- matching: normalized (casefold + whitespace collapse) evidence_text containment "
        "first, evidence_text_full_page as the fallback; failing both, per-line coverage "
        f"of the evidence over the page at >= {page_offset.LINE_COVERAGE_THRESHOLD:.0%} decides "
        "(cover pages and TableFormer cells serialize in a different order than the "
        "benchmark's rendering — direct containment alone would report false misses); "
        "candidates are the mapped served pages N and N+1",
        "- gold-page-0 Questions in the sample: "
        + (", ".join(page_zero_ids) if page_zero_ids else "NONE — pool has none to sample"),
        "",
        "The verdict below is for HUMAN confirmation: page metrics stay gated until it "
        "is confirmed, and no config value is changed by this probe.",
        "",
    ]
    table = ["| Question | Filing | gold pgs (0-indexed) | mapped served | verdict |",
             "|---|---|---|---|---|"]
    for question_id, verdicts in matches_by_question.items():
        question = next(q for q in questions if str(q["financebench_id"]) == question_id)
        table.append(
            f"| {question_id} | {question['doc_name']} | "
            + ", ".join(str(v["gold_page"]) for v in verdicts) + " | "
            + "; ".join(
                f"gold pg {v['gold_page']}: N={v['served_page']}/N+1={v['served_page'] + 1}"
                for v in verdicts
            ) + " | "
            + ", ".join(f"gold pg {v['gold_page']}: {v['match']}" for v in verdicts) + " |"
        )
    payload = "\n".join(
        header + blocks + ["", "## Verdicts", ""] + table + ["", f"**Overall: {verdict}**", ""]
    )
    path.write_text(payload, encoding="utf-8")


def print_digest_summary(
    questions: Sequence,
    matches_by_question: dict[str, list[dict]],
    verdict: str,
    results_dir: Path,
) -> None:
    """The compact terminal summary: Question × verdict table + the overall verdict."""
    print(f"gold_page_offset digest — {len(questions)} Questions — {results_dir / 'digest.md'}")
    for question_id, verdicts in matches_by_question.items():
        question = next(q for q in questions if str(q["financebench_id"]) == question_id)
        cells = ", ".join(f"gold pg {v['gold_page']}: {v['match']}" for v in verdicts)
        print(f"  {question_id:<24} {question['doc_name']:<32} {cells}")
    print(f"OVERALL: {verdict}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "select":
        return run_select(args)
    if args.command == "parse":
        return run_parse(args)
    if args.command == "digest":
        return run_digest(args)
    print(f"apps.worker {args.command}: not implemented yet — wired by a later ticket")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
