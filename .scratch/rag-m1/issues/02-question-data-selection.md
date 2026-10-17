# 02: Question data + doc-selection list

**What to build:** An operator runs the selection command and gets the milestone's corpus and eval inputs built deterministically: the two FinanceBench JSONLs are fetched into the git-ignored data directory (only files that are missing are fetched — a second run adds nothing), the greedy coverage algorithm derives the 20-Filing doc-selection list and writes it to the named config artifact, and the eval set — the Questions whose evidence's Filing is inside that list — is materialized as a data artifact alongside it. The command prints the covered-Question count so the 74/150 figure is visible on every run.

**Blocked by:** 01 (core-skeleton: needs the package, config layering, and test harness).

**Status:** ready-for-agent

- [ ] fetch is idempotent: first run downloads both JSONLs; second run fetches nothing
- [ ] the data directory is git-ignored; no benchmark data enters version control
- [ ] the selection command writes the 20-filing doc-selection list artifact and the 74-question eval-set artifact, and prints coverage (74/150)
- [ ] greedy selection is deterministic on ties (documented tie-break) and covered by a unit test
- [ ] Spec: spec.md (this directory) — sections Implementation Decisions, Further Notes (dataset facts)
