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
The officially stored result of the dense-mode eval run; every later config must beat it to count.

**Citation**:
A `[n]` marker in an answer referring to the n-th numbered source chunk in the prompt context.

### Metrics

**Hit@k**:
Fraction of eval questions where gold content appears among the top-k retrieved results; reported per-filing and per-page, the page variant as "any gold page" and "all gold pages".

**Page MRR**:
Mean reciprocal rank of the best gold page among retrieved results.

**Numeric match**:
Deterministic comparison of numbers extracted from the answer and the gold answer under a relative tolerance (default 1%), respecting units and rounding. Reported as a detail column in the per-question report and counted (applicable vs. n-a) in the summary, not one of the judged metrics — determinism stays a click away without crowding the judged suite.

**Faithfulness**:
Judged metric: how well the answer stays grounded in the retrieved context, measured claim by claim. A row whose contexts do not replay exactly is scored n-a rather than judged against stale text.

**Answer Precision**:
Judged metric: claim-level precision of the answer against the gold answer — how many of the answer's claims the gold answer supports. Reported without contexts so replay drift never blocks it.

**Answer Recall**:
Judged metric: claim-level recall against the gold answer — how many of the gold answer's claims the answer captures. Reported without contexts so replay drift never blocks it.
### Serving

**Endpoint**:
An OpenAI-compatible service URL backing chat or embeddings, behind one config block; swapping providers means editing config/env only, never pipeline code.

**Retrieval mode**:
Either `dense` (single dense query) or `hybrid` (dense + BM25 sparse prefetched and fused with reciprocal rank fusion).
_Avoid_: search mode
