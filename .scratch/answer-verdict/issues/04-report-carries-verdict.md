# 04: The report carries the verdict

**What to build:** The per-Question report becomes the one file an evaluator reads, and it now answers "was the answer right?" in a single cell.

The report joins `answer_verdict` from the judge file and drops the three retired metric cells and `context_replay`. The column set is exactly the eighteen-column contract, and the verdict sits where the retired cells were, just before Numeric match. Numeric match keeps its place, because a row with `numeric_match` false and a `correct` verdict is the row worth reading.

A row without a verdict reads `n-a` in that cell. This is the existing staging rule: a `--judge none` round, a quota stop, or a judge error all leave an `n-a` the reader can see, never a zero and never a hidden column.

The join key stays `(financebench_id, mode)`, and the report stays derived: it is rewritten in place from the ledger and the judge file on every run, and deleting it is always safe.

**Blocked by:** 03 — The verdict pass — one judge call per answered Question

**Status:** resolved

- [ ] The report's column set is exactly the eighteen-column contract, with `answer_verdict` in place of the retired cells.
- [ ] No column for a retired metric, and no `context_replay` column, appears in the report.
- [ ] `answer_verdict` reads `n-a` until that row has a verdict, and the verdict appears once it exists.
- [ ] The join stays keyed by `(financebench_id, mode)`, ledger order is kept, and the report is rewritten in place rather than appended.
- [ ] A ledger row with no judge-file row produces `n-a` and no error.

## Answer

`reporting.REPORT_COLUMNS` is exactly the eighteen-column contract, with `answer_verdict` immediately before `numeric_match` and no retired metric or `context_replay` column. The report joins the ledger and judge file on `(financebench_id, mode)`, keeps ledger order, reads `n-a` until a verdict exists (including `--judge none`, quota stops, and judge errors), and rewrites in place as a derived artifact. Merged as `9a2260e`, with nine offline tests in `tests/test_reporting.py`.
