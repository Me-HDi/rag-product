# 05: Baseline re-point + old artifacts cleanup

**What to build:** The baseline marker learns the new-suite artifacts and the new metric snapshot, and the old run artifacts go away. `--mark-baseline` writes `baseline.json` pointing at a completed run's current artifacts (ledger, judge sidecar, report, summaries, manifest) with the metrics snapshot under the new metric names. In the same change, ALL old run artifacts under the results directory are deleted — old-format ledgers, summaries, manifests, ragas sidecars, the old baseline, console logs — while the four committed id files stay; git history preserves every deleted number. (Marking THE sample baseline on the live sample round is operator-paced work after this ticket, per the spec's staging story.)

**Blocked by:** 02, 03, 04 (the new artifact set whose paths and names the marker must record).

**Status:** ready-for-agent

- [ ] With `--mark-baseline`, `baseline.json` records: config, primary run mode, models, top_k, question ids, metrics snapshot (new names), and paths to the ledger CSV, judge sidecar, report CSV, summary CSV/JSON, and manifest.
- [ ] Without the flag, the marker is never written and an old one is silent evidence only.
- [ ] Deleted from the results directory: every old-format CSV/summary/manifest/ragas sidecar, the old `baseline.json`, and the old run console logs; the committed id files (`sample_day1`, `sample_11_balanced`, `ragas_subset`, `ragas_smoke`) remain.
- [ ] Post-cleanup inventory: the results directory holds only the id files (plus whatever the next live run writes).
