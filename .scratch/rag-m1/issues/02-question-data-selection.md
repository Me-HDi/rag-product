# 02: Question data + doc-selection list

**What to build:** An operator runs the selection command and gets the milestone's corpus and eval inputs built deterministically: the two FinanceBench JSONLs are fetched into the git-ignored data directory (only files that are missing are fetched — a second run adds nothing), the greedy coverage algorithm derives the 20-Filing doc-selection list and writes it to the named config artifact, and the eval set — the Questions whose evidence's Filing is inside that list — is materialized as a data artifact alongside it. The command prints the covered-Question count so the 74/150 figure is visible on every run.

**Blocked by:** 01 (core-skeleton: needs the package, config layering, and test harness).

**Status:** resolved

- [x] fetch is idempotent: first run downloads both JSONLs; second run fetches nothing
- [x] the data directory is git-ignored; no benchmark data enters version control
- [x] the selection command writes the 20-filing doc-selection list artifact and the 74-question eval-set artifact, and prints coverage (74/150)
- [x] greedy selection is deterministic on ties (documented tie-break) and covered by a unit test
- [x] Spec: spec.md (this directory) — sections Implementation Decisions, Further Notes (dataset facts)

## Resolution

Branch `feat/02-question-data-selection`, merged to `milestone-1` (commits 702ead0, eb7b925, e863a74, 271f831). `rag_core.data` idempotent fetcher (missing-only, seam-tested), `rag_core.selection` greedy coverage (pure, tested: ties broken by lexicographically greatest doc_name on equal gain — the only rule reproducing the verified pick order; shuffle-invariant). `python -m apps.worker select` fetches → selects → writes `configs/docs_20.txt` (committed) + `data/eval_set.json` (74 Questions, git-ignored), prints `covered 74/150`; second run fetched `[]` (both JSONLs `already_present`). Gates: pytest 36 passed, ruff clean.

Deviation: ticket-named upstream `mitinthefield/financebench` (and `Plaban81/…`) HuggingFace datasets answer 401 (gated) anonymously. Fallback verified: raw GitHub `patronus-ai/financebench` files are md5-identical (150 + 361 rows) to the `.scratch/financebench` reference copies; URLs documented in `src/rag_core/data.py`. Note for ticket 04: PDF downloads may face the same upstream gating — check `financebench_document_information.jsonl` `doc_link` values and if gated, find the PDF-access route used by `patronus-ai` repo or use the pending `pdfs_list.txt` source.
