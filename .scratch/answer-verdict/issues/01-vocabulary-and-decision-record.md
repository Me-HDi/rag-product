# 01: Vocabulary and the decision record

**What to build:** The repo's language carries the new judged suite before any code speaks it, as `CODING_STANDARDS.md` requires ("a new concept gets an entry first, then config, code, and docs speak one noun").

Three glossary entries retire: Faithfulness, Answer Precision, Answer Recall. Four arrive:

- **Answer Verdict** — one class per Question: `correct`, `incorrect`, or `refusal`.
- **Accuracy** — the share of judged Questions whose Answer Verdict is `correct`.
- **Refusal rate** — the share of judged Questions whose Answer Verdict is `refusal`.
- **Incorrect rate** — the share of judged Questions whose Answer Verdict is `incorrect`.

The Baseline entry is restated so "beats the Baseline" has a definition: Accuracy rises and the Incorrect rate does not rise.

`insufficient` and `refusal` are recorded as distinct terms, because they are not the same thing. `insufficient` is a cause: the answer took the declared insufficiency escape, or no source was retrieved. `refusal` is a verdict: the answer declines the Question. A row is one or the other, and the verdict is what the rates count.

ADR-0006 records the replacement and states that it supersedes the judged-metric portion of ADR-0004. ADR-0004 is not edited; ADRs are history.

The coding-standards precedent sentence that cites the three retired entries is repaired, because after this ticket it points at entries that no longer exist.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [ ] The glossary holds Answer Verdict, Accuracy, Refusal rate, and Incorrect rate, and no longer holds Faithfulness, Answer Precision, or Answer Recall.
- [ ] The glossary states the three verdict values, states that a `refusal` counts against Accuracy, and separates `insufficient` (a cause) from `refusal` (a verdict).
- [ ] The Baseline entry defines "beats the baseline" as Accuracy up with the Incorrect rate not up.
- [ ] ADR-0006 exists, records the trade-off (three interpretable rates and one judge call per Question, in exchange for losing claim-level partial credit), and states the part of ADR-0004 it supersedes.
- [ ] ADR-0004 is unedited.
- [ ] The coding-standards precedent sentence no longer cites a retired entry.

## Answer

`GLOSSARY.md` now holds Answer Verdict, Accuracy, Refusal rate, and Incorrect rate; the three claim-level entries are gone. The Baseline entry defines "beats the Baseline" as Accuracy up with the Incorrect rate not up, and separates `insufficient` (a cause) from `refusal` (a verdict). ADR-0006 records the replacement and supersedes the judged-metric part of ADR-0004 without editing ADR-0004; the coding-standards precedent now cites the new entries. Merged as `6d9dfb2`.
