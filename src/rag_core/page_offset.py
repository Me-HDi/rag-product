"""The additive gold-page-offset mapping: gold (0-indexed) → served (1-indexed).

FinanceBench gold pages are published 0-indexed (whole range 0..303); served pages —
what Chunks carry and Citations show — are 1-indexed, straight from Docling provenance
(`parsing.served_page` pins that side). One additive adjustment maps between the two
worlds: `configs` carry `gold_page_offset` (default 1), and it is CONFIRMED EMPIRICALLY
by the `python -m apps.worker digest` probe before any page-based metric is trusted
(page-metric gating, spec Implementation Decisions).

`served_page()` here is the mapping of a gold page; nothing page-based may bypass it.
Out-of-range inputs are an explicit error, never a clamp: a wrong page must fail
loudly rather than quietly point at a neighboring page and contaminate a metric.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

QuestionRecord = Mapping  # a FinanceBench Question as stored in the eval set


def stride_sample_indices(count: int, k: int) -> list[int]:
    """`k` indices evenly spread across `0..count-1`, first and last inclusive.

    The digest's stride rule: pure floor arithmetic, no randomness — the same
    pool always yields the same sample. `count <= k` returns every index (the
    sample degrades to the whole pool rather than duplicating).
    """
    if count <= 0 or k <= 0:
        return []
    if count <= k:
        return list(range(count))
    if k == 1:
        return [0]
    return [i * (count - 1) // (k - 1) for i in range(k)]


def has_gold_page_zero(question: QuestionRecord) -> bool:
    """Whether any Evidence of the Question sits on gold page 0 (published 0-indexed)."""
    return any(
        int(entry.get("evidence_page_num", -1)) == 0 for entry in question["evidence"]
    )


def sample_digest_questions(
    questions: Iterable[QuestionRecord], cached_doc_names: Iterable[str], *, sample_size: int = 10
) -> list[QuestionRecord]:
    """The digest's deterministic sample: cached pool sorted by id, strided, page-0 anchored.

    Documented rules (unit-tested here):

    1. Pool = Questions whose own Filing (doc_name) has a parse-cache entry — the probe
       runs off the live corpus, so unsampled Filings would force a parse just to look.
    2. Sorted by `financebench_id`, then `stride_sample_indices` picks `sample_size`
       of them evenly. Any input order gives the same sample.
    3. Page-0 anchor: a sampled Question MUST sit on gold page 0 (the mapping's
       headline case). When the stride missed every page-0 Question in the pool,
       the first sorted page-0 Question backfills the LAST stride pick — the sample
       never grows past `sample_size` and the substitution is reported in the digest
       header, not silent.
    """
    cache = set(cached_doc_names)
    pool = sorted(
        (question for question in questions if str(question["doc_name"]) in cache),
        key=lambda question: str(question["financebench_id"]),
    )
    sampled = [pool[index] for index in stride_sample_indices(len(pool), sample_size)]
    if sampled and not any(has_gold_page_zero(q) for q in sampled):
        anchor = next((q for q in pool if has_gold_page_zero(q)), None)
        # a pool without any page-0 Question has no anchor to pull in (the digest
        # command reports that separately); here the sample stays the plain stride
        if anchor is not None and anchor not in sampled:
            sampled[-1] = anchor
            sampled = sorted(sampled, key=lambda question: str(question["financebench_id"]))
    return sampled


def served_page(gold_page: int, offset: int, *, page_count: int | None = None) -> int:
    """Map a gold page (0-indexed) to its served page (1-indexed): gold + offset.

    The behavior at the edges is explicit, not clamped:

    - `gold_page < 0` → `ValueError` (gold pages are 0-indexed; below that is no page).
    - the mapped result with `page_count` given must exist in 1..page_count, else
      `ValueError` — the max in-range gold page is `page_count - offset`
      (e.g. gold 10 with offset 1 is the last gold page of an 11-page Filing).
      Without `page_count` only the syntax of the mapping is checked, since page
      counts vary per Filing (gold pages range 0..303 globally).
    """
    if gold_page < 0:
        raise ValueError(f"gold pages are 0-indexed, got {gold_page}")
    mapped = gold_page + offset
    if page_count is not None and not 1 <= mapped <= page_count:
        raise ValueError(
            f"gold page {gold_page} + offset {offset} = served page {mapped} "
            f"is outside this filing's pages 1..{page_count}"
        )
    return mapped


# --- matching: the normalized verdict heuristic behind the digest's verdict lines


def normalize_text(text: str) -> str:
    """Casefold + collapse whitespace: the digest's documented matching normalization.

    Layout differences between the benchmark's evidence renderings and Docling's
    page serialization (line breaks, spacing, case) are not content; normalized
    containment decides the match. Punctuation is kept — numbers and symbols are
    the content of these Filings.
    """
    return " ".join(text.casefold().split())


def match_in_pages(
    evidence_text: str, evidence_text_full_page: str, page_n_text: str, page_n1_text: str
) -> str:
    """Where the Evidence lives among the two candidate pages: `"N"`, `"N+1"` or `"none"`.

    Golden rule, per candidate page, NORMALIZED (casefold + whitespace collapse):

    1. Direct containment: normalized `evidence_text` CONTAINED in the normalized
       parsed page text is a hit; otherwise the normalized `evidence_text_full_page`
       must be contained (the excerpt may not carry every line the benchmark's own
       full-page rendering has).
    2. Line-coverage fallback: containment fails whenever the page serializes its
       content in a different order than the benchmark's own rendering — cover pages
       interleave columns, TableFormer cells come in table order. Each non-empty
       evidence line of BOTH evidence texts is checked for containment; a page
       containing at least `LINE_COVERAGE_THRESHOLD` (0.8) of them is a hit.

    The full-page text is only the FALLBACK for direct matching — an excerpt hit is
    the stronger signal and never widened. Checking stops at the first hit: `N`
    beats `N+1`, since the digest verdict hinges on whether the CURRENT offset
    lands the evidence on N.
    """
    evidence = normalize_text(evidence_text)
    evidence_full = normalize_text(evidence_text_full_page)
    for position, page_text_value in (("N", page_n_text), ("N+1", page_n1_text)):
        page = normalize_text(page_text_value)
        if (evidence and evidence in page) or (evidence_full and evidence_full in page):
            return position
        lines = [
            normalize_text(line)
            for line in f"{evidence_text}\n{evidence_text_full_page}".split("\n")
            if line.strip()
        ]
        if lines and page:
            coverage = sum(1 for line in lines if line in page) / len(lines)
            if coverage >= LINE_COVERAGE_THRESHOLD:
                return position
    return "none"


def question_matches(
    question: QuestionRecord, *, offset: int, page_texts: Mapping[int, str]
) -> list[dict]:
    """Per-gold-page verdict records for one Question: gold page, mapped page, match.

    `page_texts` maps served page → parsed text of that page (from the parse
    cache); a candidate page missing from it (beyond the parsed document, or the
    Filing unparsed) counts as `none`, not as a hit.
    """
    verdicts: list[dict] = []
    for gold_page in sorted({int(entry["evidence_page_num"]) for entry in question["evidence"]}):
        entries = [e for e in question["evidence"] if int(e["evidence_page_num"]) == gold_page]
        evidence_text = "\n".join(str(entry.get("evidence_text", "")) for entry in entries)
        evidence_full = "\n".join(
            str(entry.get("evidence_text_full_page", "")) for entry in entries
        )
        mapped = served_page(gold_page, offset)
        verdicts.append(
            {
                "gold_page": gold_page,
                "served_page": mapped,
                "match": match_in_pages(
                    evidence_text,
                    evidence_full,
                    page_texts.get(mapped, ""),
                    page_texts.get(mapped + 1, ""),
                ),
            }
        )
    return verdicts


def overall_verdict(matches_by_question: Mapping[str, list[dict]]) -> str:
    """The digest's overall line: `served = gold + 1 ✓`, or the contradicting ids.

    Confirmation means EVERY sampled gold page matched at its mapped served page
    N. Any `N+1` (evidence a page beyond the current mapping) or `none` (evidence
    nowhere among the candidates) contradicts, and the line names the Question
    ids with what they showed, so a human decides on the offset — the probe
    never auto-switches it.
    """
    contradictions = []
    for question_id, verdicts in sorted(matches_by_question.items()):
        for verdict in verdicts:
            gold = verdict["gold_page"]
            if verdict["match"] == "N+1":
                contradictions.append(f"{question_id} (gold pg {gold}: found on N+1, not N)")
            elif verdict["match"] == "none":
                contradictions.append(f"{question_id} (gold pg {gold}: no match)")
    if not contradictions:
        return "served = gold + 1 \u2713"
    return "contradiction — offset NOT confirmed: " + "; ".join(contradictions)




# --- digest rendering: the markdown blocks a human reads to confirm the offset


MAX_QUOTED_CHARS = 1200  # quoted page/evidence text cap: the digest stays a small artifact

LINE_COVERAGE_THRESHOLD = 0.8  # fallback matching: this share of evidence lines decides

MATCH_NOTES = {
    "N": "matched on the mapped served page",
    "N+1": "NOT on N; found one page beyond the current mapping",
    "none": "no match among the candidate pages",
}


def clip_quoted(text: str) -> str:
    """Quote text clipped for the digest artifact; the cut is never silent."""
    if len(text) <= MAX_QUOTED_CHARS:
        return text
    return text[:MAX_QUOTED_CHARS] + f" …[+{len(text) - MAX_QUOTED_CHARS} chars truncated]"


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in clip_quoted(text).split("\n"))


def render_question_block(
    question: QuestionRecord,
    *,
    offset: int,
    parsed_by_doc: Mapping,
    verdicts: Sequence[dict],
) -> str:
    """The markdown block one Question digests: gold text beside both candidate pages.

    Structure (per ticket/spec): the Question's identity, its gold pages 0-indexed
    next to BOTH mapped candidate served pages (N and N+1), the gold evidence
    passage, then the parsed text of each candidate page straight from the parse
    cache — plus whether that Filing came from the cache (`cached: true`). A
    candidate page beyond the Filing's parsed page count is labeled, not blanked.

    `parsed_by_doc` maps doc_name → ParsedFiling (the canned parse-cache entries
    in tests); page text is serialized the same way the probe feeds from:
    `parsing.page_text`.
    """
    from rag_core import parsing  # deferred: rendering stays independent of the parsers

    doc_name = str(question["doc_name"])
    parsed = parsed_by_doc.get(doc_name)
    lines: list[str] = [
        f"### {question['financebench_id']} — {doc_name} ({question['question_type']})",
        "",
        "gold page(s) (0-indexed): "
        + ", ".join(str(v["gold_page"]) for v in verdicts)
        + f" — offset = {offset}",
        "mapped served pages: "
        + "; ".join(
            (
                (
                    f"gold pg {v['gold_page']}: "
                    if len(verdicts) > 1
                    else ""
                )
                + f"N={v['served_page']} (also printed: N+1={v['served_page'] + 1})"
            )
            for v in verdicts
        ),
        "parsed document: "
        + (
            "cache hit (parsed at most once across runs)"
            if parsed.cached
            else "parsed fresh this run"
        ),
    ]
    for verdict in verdicts:
        gold = verdict["gold_page"]
        lines += [
            "",
        f"verdict: gold pg {gold} → {verdict['match']} ({MATCH_NOTES[verdict['match']]})",
            "",
            f"**gold evidence (gold pg {gold})**",
            "",
            _quote(
                "\n---\n".join(
                    str(entry.get("evidence_text") or entry.get("evidence_text_full_page", ""))
                    for entry in question["evidence"]
                    if int(entry["evidence_page_num"]) == gold
                )
            ),
        ]
        for candidate in (verdict["served_page"], verdict["served_page"] + 1):
            beyond = parsed.page_count < candidate
            lines += [
                "",
                f"**parsed text of served page {candidate}**",
                "",
                (
                    f"> served page {candidate} — beyond this Filing's "
                    f"{parsed.page_count} parsed pages: [missing]"
                    if beyond
                    else _quote(parsing.page_text(parsed, candidate))
                ),
            ]
    return "\n".join(lines)


def cached_doc_names_for(doc_names: Iterable[str], *, cache_dir) -> set[str]:
    """The doc_names of `doc_names` with a parse-cache entry under `cache_dir`.

    The pool filter of the digest sample: the probe must not sample a Question
    whose Filing would force a parse just to look. Cache entry names embed the
    filing identity (`<doc_name>-<pdf sha16>-docling-<version>.json`), so matching
    is by `<doc_name>-` prefix — doc_names may themselves contain dashes.
    """
    cache_dir = cache_dir if hasattr(cache_dir, "glob") else cache_dir
    files = [path.name for path in cache_dir.glob("*.json")]
    return {name for name in doc_names if any(f.startswith(f"{name}-") for f in files)}
