# 02: One owner for the verdict vocabulary

**What to build:** The three verdict strings and the judged-metric name get exactly one owner, in the module that already owns the judged vocabulary — the same arrangement that ended the `JUDGE_METRICS` / `JUDGED_METRICS` split. The prompt, the judge file, the report, and both summary renderers import them and never restate a literal, so the four surfaces cannot drift.

The Citation-marker pattern moves to the module that already owns answer-text vocabulary. The judged pass must remove `[n]` markers before the answer reaches the judge, and a module-level import between the judged pass and the deterministic scorer would close an existing import cycle. Moving the pattern to the shared vocabulary module keeps one owner and breaks the cycle.

This ticket changes no behaviour. It is the prefactor that makes the metric swap a small change: the strings exist once, and every later ticket consumes them.

**Blocked by:** 01 — Vocabulary and the decision record

**Status:** resolved

- [ ] Exactly one module defines the verdict values and the judged-metric tuple; every other module imports them.
- [ ] The Citation-marker pattern has one owner, and both the deterministic scorer and the judged pass import it from there.
- [ ] The existing test suite passes unchanged, and no metric name, column, or artifact shape changes.

## Answer

`eval_summary.py` is the one owner: `VERDICTS = ("correct", "incorrect", "refusal")`, `ANSWER_VERDICT_METRIC`, and `JUDGED_METRICS = (ANSWER_VERDICT_METRIC,)`. The prompt, judge file, report, summary CSV, and console all import them. `prompts.CITATION_MARKERS` is the one Citation-pattern owner, imported by both the deterministic scorer and the judged pass (no import cycle). No behaviour or artifact shape changed. Merged as `cc38725`.
