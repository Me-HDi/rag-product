# Answer verdict replaces the claim-level judged suite

The judged suite returned three 0..1 scores — `faithfulness`, `answer_precision`, and
`answer_recall` — and the operator had to read a distribution to reach a verdict they
already held. Three costs came with it: interpretation (a row whose answer
reaches the right conclusion with the wrong number scores the same as an answer wrong in
every way), spend (up to 8 judge calls for one Question), and coupling (`faithfulness`
needs the retrieved contexts, so the judged pass rebuilds a retriever and replays chunks
from the embed cache). This record decides the replacement: one judged Answer Verdict per
Question, one of `correct`, `incorrect`, or `refusal`, from a ragas `DiscreteMetric` over
the Question, the gold answer, and the stored answer. A flagged refusal (`insufficient`
true) becomes `refusal` with zero judge calls, so the judge prices only the rows that
produced a real answer. The judged pass reads the ledger and the gold answer and needs no
contexts, Qdrant, or embed cache. The summary reports Accuracy, Refusal rate, and
Incorrect rate as three separate rates, each with the count of rows behind it. This ADR
records the decision; the implementation lands as its own change.

`insufficient` stays a CAUSE — the answer took the declared insufficiency escape, or no
source was retrieved — while `refusal` is a VERDICT — the answer declines the Question. A
row is one or the other, and the verdict is what the rates count.

## Status

accepted

## Considered Options

- **Keep the claim-level suite.** It answers a different question: the operator wants a
  class, not a score. A right conclusion with one wrong number scores precision and
  recall 0.0, the same as an answer wrong in every way; the stored Baseline records
  exactly that, with two judged rows and both means at 0.0. Rejected.
- **Keep `faithfulness` and add the verdict.** Faithfulness is the only consumer of
  replayed contexts; keeping it keeps the retriever construction, the embed-cache read,
  and the fingerprint comparison that make the judged pass expensive and machine-bound.
  It also spends judge calls buying a distinction the deterministic `insufficient` flag
  already knows. Rejected — the one-call budget is not real while faithfulness stays.
- **Map a rubric score onto three classes.** The collections package ships no discrete
  metric; its nearest neighbours return a score or a binary pass. Mapping either back to
  the three classes invents a threshold the operator rejected. Rejected.
- **Chosen: one `DiscreteMetric` per answered Question.** Allowed values `correct`,
  `incorrect`, `refusal`, in glossary order; inputs are the Question, the gold answer,
  and the answer with citation markers stripped. A flagged refusal writes `refusal` with
  no judge call. The summary carries three rates with their judged and `n-a` counts, and
  a config beats the Baseline when Accuracy rises and the Incorrect rate does not rise.

## Consequences

- The judged pass spends at most one judge call per answered Question and zero on a
  flagged refusal, instead of up to 8 calls per row. On the 11-Question sample, whose
  ledger holds 5 flagged refusals, a complete verdict pass is at most 6 calls.
- Three interpretable rates replace one score: Accuracy, Refusal rate, and Incorrect
  rate, each reported with the count of rows behind it and the `n-a` count beside it.
  Refusals count against Accuracy, and the three rates sum to 100% over judged rows.
- The judged pass no longer touches retrieval: no replayed contexts, no retriever, no
  Qdrant, and no embed cache. A stored ledger can be judged on any machine.
- In exchange, claim-level partial credit is gone. An answer earns one of three classes,
  not a fraction of its claims; a right conclusion with wrong numbers reads `incorrect`
  with no credit for the direction.
- The retired 0..1 numbers are not comparable to the new verdicts. No translation exists
  between a claim-level score and a three-way class, so the old numbers keep their
  meaning only as history and their artifacts retire with the metric.
- This ADR supersedes the judged-metric portion of
  ADR-0004: the `faithfulness` / `answer_precision` / `answer_recall` suite and its
  `atomicity` / `coverage` knobs. ADR-0004 is not edited; ADRs are history. ADR-0004's
  resumability key, judging defaults, and daily-quota stop behaviour remain in force.
- The judge remains the config's own `eval.judge_llm` Endpoint at temperature 0 through
  the ADR-0002 retry policy, so the provider-agnostic rule holds.
