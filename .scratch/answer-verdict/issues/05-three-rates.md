# 05: Three rates, no single score

**What to build:** The summary reports the Answer Verdict distribution as three separate rates, so a refusal trend cannot hide inside one number.

Accuracy is `correct / judged`, Refusal rate is `refusal / judged`, and Incorrect rate is `incorrect / judged`. The three use the same denominator, so they sum to 100% whenever the group has judged rows. A refusal counts against Accuracy: the Eval set holds no unanswerable Question, so a refusal is always a failure here.

The summary CSV keeps its shape of one row per Question type plus `overall`. Each rate is followed by its own denominator column, the count of judged rows behind it, exactly as the page metrics already pair a mean with its ranked count. The canonical JSON carries, per group, the three verdict counts, the `n-a` count, and the three rates with their judged counts — the same three-part shape the stored Numeric match numbers already use (a rate, its denominator, its `n-a` count).

The console prints one table whose columns match the CSV. There is no second block and no combined score anywhere.

A `--judge none` round carries no `judge` block at all. No rate reads zero, because zero would be a claim the round cannot support. This is the `n-a` rule applied to a whole surface: a metric whose event has not happened yet says so.

**Blocked by:** 03 — The verdict pass — one judge call per answered Question

**Status:** resolved

- [ ] The summary CSV holds one row per Question type plus `overall`, with Accuracy, Refusal rate, and Incorrect rate each followed by its denominator column.
- [ ] The summary JSON holds, per Question type and overall, the three verdict counts, the `n-a` count, and the three rates with their judged counts.
- [ ] The three rates sum to 100% whenever the group has judged rows, and each rate is `null` when its denominator is zero.
- [ ] The console prints one table whose column set matches the summary CSV.
- [ ] A `--judge none` round prints `n-a` for every rate, writes no `judge` block, and never prints a zero rate.
- [ ] No surface prints a single combined score.

## Answer

The summary carries a `judge` block per Question type and overall: the three verdict counts, the `n-a` count, and `accuracy` / `refusal_rate` / `incorrect_rate` each as `{rate, judged, na}`. The three rates share `judged` and sum to 1 when it is non-zero. `SUMMARY_COLUMNS` pairs each rate with its judged count; the console prints one table with the same column set and no second block or combined score. A `--judge none` round writes no `judge` block, and both renderers show `n-a` / `-` rather than a zero rate. Merged as `22b0d67`.
