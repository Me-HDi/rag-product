# 06: The Baseline marker under the new suite

**What to build:** The Baseline marker records the new suite, so the bar the next config must beat exists under the current metric names.

`--mark-baseline` records the verdict distribution, the three rates, and their counts, copied from the run's own summary so the marker and the summary cannot disagree. No retired metric name can ride the marker.

A `--judge none` round records the block with zero counts and null rates: the names are present, the absent numbers are marked absent rather than faked, which is the JSON world's version of `n-a`.

The comparison rule from the restated glossary becomes executable here: a config beats the Baseline when Accuracy rises and the Incorrect rate does not rise. The Refusal rate carries no separate gate, because a refusal already costs Accuracy.

Marking stays an explicit operator action on a completed run. A partial round never silently becomes THE Baseline.

**Blocked by:** 05 — Three rates, no single score

**Status:** resolved

- [ ] `--mark-baseline` on a completed run writes a marker carrying the verdict distribution, the three rates, and their counts.
- [ ] The marker's numbers match the summary block of the same run.
- [ ] No retired metric name appears in the marker.
- [ ] A `--judge none` round's marker records zero counts and null rates, and still offers no fake score.
- [ ] The marker is written only when the flag is passed, and a partial round can never become the Baseline.

## Answer

`write_baseline` copies the summary's deterministic `overall` block and its `judge.overall` block verbatim, so the marker and the summary cannot disagree; no retired metric name can appear. `--judge none` records the block with zero counts and every rate `null`. The marker is written only with `--mark-baseline`, and `_assert_baseline_ready` refuses a stopped answer pass, a stopped judged pass, or a completed pass holding `n-a` verdicts — a partial round never silently becomes THE Baseline. Merged as `58ae30f`.
