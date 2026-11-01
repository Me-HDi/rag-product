# 03: Final per-question report CSV

**What to build:** Each run produces ONE committed per-question report per (config, mode): a derived CSV joining the append-only ledger and the judge sidecar on `(financebench_id, mode)`, with the exact column contract of the spec (deterministic retrieval metrics + the three judged metrics + helpful details; `retrieved_docs` deliberately dropped since doc names ride inside the `doc:page` pairs). Rewritten in place every run — never appended, never the source of truth. Readable mid-staging: judged cells read `n-a` until that row's judgment exists.

**Blocked by:** 02 (the judged pass rail this artifact surfaces).

**Status:** ready-for-agent

- [ ] Report CSV per (config, mode) with contract columns in EXACT order: `financebench_id, mode, config, question, type, gold_doc, gold_pages, gold_served_pages, retrieved_pages, filing_hit, any_gold_page_hit, all_gold_pages_hit, page_mrr, insufficient, answer, gold_answer, answer_precision, answer_recall, faithfulness, numeric_match, context_replay`.
- [ ] Join keyed `(financebench_id, mode)`; a rerun REWRITES the report (idempotent, no duplicate rows) and never touches the ledger or sidecar sources.
- [ ] Judged cells `n-a` for rows not yet judged; judged values filled when the sidecar row exists; a drift row shows its judged factual metrics with faithfulness `n-a`; an insufficiency row shows all judged cells `n-a`.
- [ ] Detail columns faithful to the ledger: question/type/gold doc+pages/offset-mapped served pages/retrieved page pairs in rank order/hit flags/MRR/insufficiency/answer/gold answer/numeric verdict.
- [ ] The runner writes the report after each mode's passes within the same invocation, path recorded in the run record; deterministic-only rounds (`--judge none`) still produce the report with all judged cells `n-a`.
