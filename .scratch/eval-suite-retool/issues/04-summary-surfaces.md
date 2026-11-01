# 04: Summary surfaces — CSV, JSON judged block, one console table

**What to build:** The summary becomes the type-broken aggregation of ONLY the new metric suite, in the committed human CSV plus the canonical JSON, rendered from one summary dict. New human summary CSV with one row per Question type (`domain-relevant`, `metrics-generated`, `novel-generated`) plus `overall`; metric columns each followed by a paired coverage-count column. The JSON summary keeps its deterministic block as-is and gains the judged block per type and overall with mean/ranked/n-a counts, `numeric_na` preserved, and no ragas block. The console prints ONE table whose column set matches the CSV — the old separate judged console block dies.

**Blocked by:** 02 (the judged suite feeding the aggregates).

**Status:** ready-for-agent

- [ ] Summary CSV per (config, mode) with rows = the three Question types + `overall` and columns `n, filing, any_pg, all_pg, page_mrr, answer_precision, answer_recall, faithfulness` each followed by a paired coverage column (`*_ranked`, plus `page_mrr_ranked`).
- [ ] Judged means run over finite judged cells only, with `n-a` counts beside; drift-gated faithfulness and insufficiency rows contribute coverage counts, never fake values; deterministic columns behave exactly as today.
- [ ] Summary JSON: deterministic block unchanged; judged block per type + overall (`mean`, `ranked`, `na` per metric); `numeric_na` preserved; no ragas block; replay-class ledger only where meaningful.
- [ ] Console prints one summary table matching the CSV column set; no second judged console block remains.
- [ ] Both surfaces derive from one summary dict per (config, mode); `--judge none` rounds render with judged columns absent-but-marked rather than as zeroes.
