# RAG Product

A retrieval-augmented QA system over SEC filings, evaluated end-to-end on a curated subset of FinanceBench. One context for milestone 1.

## Language

### Sources & retrieval units

**Filing**:
A single SEC source PDF used as a retrieval source (e.g., `AMD_2022_10K.pdf`). The repo never says "document" for this concept.
_Avoid_: document, PDF (when talking about the notion, not the artifact type), filing set

**doc_name**:
The canonical string identifier of a filing; it is exactly the upstream file stem (`<doc_name>.pdf`). Appears as-is in question metadata, chunk payloads, and the doc-selection list.

**Chunk**:
The unit of retrieval produced by parsing and chunking a filing; carries doc_id, doc_name, page, section_path, chunk_hash, and text. Payload text carries the contextual header — doc_name and headings path on one ` > ` line, a blank line, then the chunker's text (ADR-0005).

**chunk_hash**:
The content identity of a chunk; same chunk_hash means the same chunk regardless of when it was (re)built.

### Pages

**Served page**:
The 1-indexed page number attached to chunks and shown in citations; comes from Docling page provenance.

**Gold page**:
The FinanceBench evidence page number of a question, published 0-indexed (whole range 0..303). Never display it raw next to served pages without conversion.
_Avoid_: evidence page number (ambiguous about indexing)

**Gold page offset**:
The additive adjustment that maps a gold page to the world of served pages, confirmed empirically before any page metric is trusted.

### Benchmark & evaluation

**Question**:
A FinanceBench benchmark item with financebench_id, company, doc_name, question_type, question, answer, justification, and evidence. In this repo, "question" always means this benchmark item, never a generic end-user prompt.
_Avoid_: sample, example

**Question types**:
The three balanced benchmark categories: `domain-relevant`, `metrics-generated`, `novel-generated` (50 each in the open set).

**Evidence**:
The gold supporting passages of a question. A question's evidence always lives in exactly one filing but may span several pages.

**Doc-selection list**:
The ordered set of filings chosen greedily to maximize covered questions (milestone: top 20, covering 74 of 150 open questions); stored as `configs/docs_20.txt`.

**Eval set**:
The questions whose evidence's filing is inside the doc-selection list (74 questions at milestone 1).
_Avoid_: covered set

**Baseline**:
The officially stored result of the dense-mode eval run; every later config must beat it to count. A config beats the Baseline when Accuracy rises and the Incorrect rate does not rise. No separate refusal gate exists: a `refusal` counts against Accuracy, so a config that refuses more has already paid for it.

**Citation**:
A `[n]` marker in an answer referring to the n-th numbered source chunk in the prompt context.

### Metrics

**Hit@k**:
Fraction of eval questions where gold content appears among the top-k retrieved results; reported per-filing and per-page, the page variant as "any gold page" and "all gold pages".

**Page MRR**:
Mean reciprocal rank of the best gold page among retrieved results.

**Numeric match**:
Deterministic comparison of numbers extracted from the answer and the gold answer under a relative tolerance (default 1%), respecting units and rounding. Reported as a detail column in the per-question report and counted (applicable vs. n-a) in the summary, not one of the judged metrics — determinism stays a click away without crowding the judged suite.

**Answer Verdict**:
One judged class per Question: `correct`, `incorrect`, or `refusal`. `correct` needs the gold answer's conclusion and its key numbers within the 1% relative tolerance Numeric match applies; a right conclusion with wrong numbers is `incorrect`, a caveat attached to a stated answer is not a refusal, and extra true facts do not hurt. A `refusal` is a VERDICT — the answer declines the Question as asked — not the `insufficient` flag, which is a CAUSE. A row carries one verdict or `n-a`; the verdict, never a score, is what the rates count.
_Avoid_: answer score, grade

**Accuracy**:
The share of judged Questions whose Answer Verdict is `correct`: `correct / judged`, where `judged` is the count of rows with a verdict. A `refusal` counts against Accuracy; a row with no verdict is `n-a` and enters neither the numerator nor the denominator.

**Refusal rate**:
The share of judged Questions whose Answer Verdict is `refusal`: `refusal / judged`. One of three separate rates, reported with the count of rows behind it and the `n-a` count beside it, so a small denominator cannot masquerade as a rate.

**Incorrect rate**:
The share of judged Questions whose Answer Verdict is `incorrect`: `incorrect / judged`. One of three separate rates, reported with the count of rows behind it and the `n-a` count beside it; the Baseline rule gates on it beside Accuracy.

**insufficient**:
The ledger flag that records a CAUSE: the answer took the declared insufficiency escape, or no source was retrieved. Distinct from `refusal`, a VERDICT: the answer declines the Question. A row is one or the other — a flagged refusal (zero judge calls) or a judged refusal from the answer's own words — and the verdict is what the rates count.
_Avoid_: refusal (when naming the flag)

### Serving

**Endpoint**:
An OpenAI-compatible service URL backing chat or embeddings, behind one config block; swapping providers means editing config/env only, never pipeline code.

**Retrieval mode**:
Either `dense` (single dense query) or `hybrid` (dense + BM25 sparse prefetched and fused with reciprocal rank fusion).
_Avoid_: search mode
