# 07: Retire the claim-level suite

**What to build:** Once every replacement is live, the old suite leaves the repository and the results directory, so nothing on either surface claims to support a metric that no longer exists.

Gone from the code: Faithfulness, FactualCorrectness, the claim-decomposition knobs, the replay machinery and its `exact` / `set` / `drift` vocabulary, the fingerprint parsing that fed it, and the test file that exists only to assert the retired shapes. The judged pass loses its retriever parameter, which by now has no caller.

Gone from the results directory: the retired judge file, its manifest, the Baseline marker, and the derived artifacts that still carry the old contract for both configs. The ledgers and the id file stay — the ledgers are paid answering work under the append-only rule, and a derived artifact loses nothing because the join rebuilds it.

The documentation surfaces follow: the README's command reference, config reference, project layout, and measurement praxis describe the new suite; the config comment that names faithfulness as the large-prompt case is reworded to the generic judge prompt. After this ticket, every metric name the README describes is a name the code writes.

This ticket is the last one for a reason: it deletes the only record of the retired numbers, and those files are not in git history.

**Blocked by:** 03 — The verdict pass — one judge call per answered Question; 04 — The report carries the verdict; 05 — Three rates, no single score; 06 — The Baseline marker under the new suite

**Status:** resolved

- [ ] No retired metric name or claim-decomposition knob survives in code, config, or the README.
- [ ] The replay machinery and its replay vocabulary are gone from the judged path.
- [ ] The test file that only asserts the retired shapes is gone, and the offline suite passes.
- [ ] The retired judge file, its manifest, the Baseline marker, and the stale old-contract derived artifacts are deleted from the results directory.
- [ ] The ledgers and the id file remain, and no append-only source was rewritten.
- [ ] Every metric name the README describes is a name the code writes.

## Answer

`stored_pairs`, `replay_class`, the `Chunk` import, and the replay/fingerprint vocabulary are gone from the judged path; the judged pass remains CSV-in / verdicts-out with no retriever parameter. `tests/test_judging_engine.py` was already deleted with ticket 03, and no replay or faithfulness test remains. The README's command, config, layout, metric, and measurement surfaces now describe only names the code writes; the `configs/m2-header1024.yaml` comment no longer names faithfulness, and `CODING_STANDARDS.md` no longer speaks of replay. After the integration suite passed (400 tests) and ruff was clean, the retired judge file, its manifest, `baseline.json`, and the six stale old-contract derived artifacts were deleted from `results/eval/`; the ledgers, deterministic manifests, `sample_11_balanced.txt`, and stage logs remain. Merged as `ec1f4da`.
