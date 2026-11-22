# 03: The verdict pass — one judge call per answered Question

**What to build:** The tracer bullet. A judged pass that writes one Answer Verdict per ledger row into the judge file, and needs nothing but text to do it.

The metric is a ragas `DiscreteMetric` whose allowed values are the three verdicts. Its inputs are the Question, the gold answer, and the stored answer with Citation markers removed. It produces the verdict string, and the library's response model supplies a rationale on the same call; the judge file does not keep the rationale.

A ledger row whose `insufficient` is true records `refusal` with zero judge calls. That is the whole cost model: refusals are free, answered rows cost one call each. The judge can still return `refusal` for an abstention phrased in the model's own words, and both paths write the same value.

The prompt carries the four boundary rules that the eval's own rows taught us. A caveat attached to a stated answer is not a refusal, so a gold `0` answered as "not explicitly outlined … the quantity is 0" reads `correct`. Same direction with different numbers is `incorrect`, so a quick ratio improving 0.53→0.57 against a gold 0.67→0.69 gets no credit. Extra true facts do not hurt; a contradicting number does. A qualitative gold needs only the conclusion. The prompt states the 1% relative tolerance that Numeric match already applies.

Because nothing reads retrieved contexts any more, the pass stops building a retriever, stops replaying chunks from the embed cache, and stops touching Qdrant. It becomes a CSV-in, verdicts-out loop that runs anywhere the ledger exists. The judge Endpoint, the ADR-0002 retry policy, the structured-output re-ask budget, and the daily-quota stop all keep their current behaviour.

A value outside the three is caught by the pass itself and recorded as a judge error on that row, so a misbehaving judge parks one row instead of stopping the round.

The manifest run record renames `rows_insufficient` to `rows_refusal`, because a row judged by the flag is no longer "not exercised". `rows_drift` disappears with the replay vocabulary.

**Blocked by:** 02 — One owner for the verdict vocabulary

**Status:** resolved

- [ ] A judged pass writes one Answer Verdict per ledger row to the judge file, and a rerun of the same `(financebench_id, mode)` keys adds no rows.
- [ ] A row whose `insufficient` is true records `refusal` with zero judge calls and no text validation.
- [ ] An answer the judge calls a refusal records `refusal`.
- [ ] The judge receives the Question, the gold answer, and the answer with Citation markers removed — no retrieved contexts, no Question type.
- [ ] The judged pass runs with no retriever, no embed cache, and no Qdrant.
- [ ] A value outside the three records that row `n-a` as a judge error and the pass continues.
- [ ] A daily-quota 429 stops the pass cleanly, keeps completed rows, and exits zero; other transport failures exit non-zero.
- [ ] The judge file's columns are exactly the six contract columns, including the verdict.
- [ ] The manifest run record reports `rows_refusal`, omits `rows_drift`, and keeps the judge-call, retry, and judge-error counts.
- [ ] The prompt states the three verdict values, the four boundary rules, and the 1% relative tolerance, and uses exactly the three placeholders the metric formats.
- [ ] The suite runs fully offline through a fake judge that returns the real protocol shape, including its rationale field.

## Answer

The judged pass writes one Answer Verdict per ledger row to `<config>_<mode>_judge.csv` (six columns, resumed by `(financebench_id, mode)`), using one ragas `DiscreteMetric` over the three verdicts. A flagged refusal writes `refusal` with zero calls and no text validation; an unflagged abstention judged `refusal` writes the same value. The judge receives the Question, gold answer, and Citation-stripped answer only — no retriever, embed cache, or Qdrant. An out-of-set value parks its row `n-a` as a judge error and the pass continues; a daily-quota 429 stops cleanly with exit 0, other transport failures exit non-zero. The manifest records `rows_refusal`, drops `rows_drift`, and keeps call/retry/error counts. The prompt states the values, four boundary rules, and the 1% tolerance with exactly three placeholders. The suite is offline through a fake judge returning the real `value`/`reason` shape. Merged as `c066c8f`.
