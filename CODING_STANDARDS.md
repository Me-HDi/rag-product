# Coding standards

The standards axis of a code review treats this file as its reference: a review is complete when every rule has been checked against the diff, and a finding quotes the rule together with the offending hunk. Mechanical rules stay out on purpose — import order, unused and undefined names, and line length are ruff's (`E`, `F`, `I`; line-length 100 in `pyproject.toml`), wired at every commit by `.pre-commit-config.yaml` — and a rule loses its place here the day a check can carry it instead. Every rule cites the failure shape it prevents, taken from this repository's own history.

## One owner per shape

Constants carrying a contract — a metric tuple, a stop-reason vocabulary, an artifact-path convention, a writer — get built in exactly one module; every other module imports and never restates. Two owners drift, and one of them lies. Retired precedents: the `_write_json` twins in `eval.py` and `judging.py`, collapsed into `reporting.write_json`; and `JUDGE_METRICS` (`judging.py`) vs `JUDGED_METRICS` (`eval_summary.py`), the same judged metric tuple in different order under different names, now one tuple in `eval_summary.py` that `judging.py` imports. Check: for every constant a diff introduces, search the tree for a near-twin that restates it instead of importing.

## Append-only sources; derived artifacts rebuild

The eval artifacts split in two: append-only sources of truth — the ledger CSV, the judge sidecar — never rewrite a row, while derived artifacts — the report CSV, the summary CSV and JSON — rewrite freely, because the join over the sources rebuilds them from scratch. A diff that mutates an append-only source, or one that treats a derived artifact as input, is a finding. The family's concrete contract (names, columns, join key) lives in the artifact modules' docstrings and in ADR-0004; the reviewer checks the classification, not the restatement. Check: every write in the diff classifies itself as source or derived, and an edit touching a source under the word "cleanup" is a finding.

## n-a is data

A surface renders honestly at every staging state: a metric whose event has not happened yet — un-answered, un-judged, replay-gated, stopped by quota — reads `n-a` wherever it appears, and `n-a` never becomes zero, `None`, a hidden column, or an error. Precedent: the judged cells in the report CSV render `n-a` before a judge pass reaches the row, and a judge-error row parks its replay verdict as `n-a`. Check: a new column or JSON key names its not-yet state; an empty string or NaN sneaking into that slot is a finding.

## Offline tests mirror real protocol shapes

The suite is network-free and Qdrant-free: everything runs through fakes whose payloads carry the real protocol's shapes — OpenAI-style bodies, the 429-vs-transient distinction ADR-0002 routes on, the retry and judge-error taxonomies — rather than hand-wrung stand-ins. A fake that diverges from the system it stands in hides the divergence until the first real round. Check: a test reaching the network or a local Qdrant is a finding, and so is a fake whose error taxonomy disagrees with the routed vocabulary above.

## Domain nouns come from the glossary

`GLOSSARY.md` is the vocabulary: a new concept gets an entry first, then config, code, and docs speak one noun. Precedent: the answer-verdict suite begins with glossary entries (Answer Verdict, Accuracy, Refusal rate, Incorrect rate) so code, README, and config surfaces can share the words. Check: a diff coining a second name for a concept the glossary already holds is a finding, in either direction — resolve it once in the glossary, then rename.

## How new rules land

A rule joins this file only with a violation this repository actually observed, stated as the judgement call it is — one no check can encode — and written with the reviewer's check it enables. Speculative rules do not land: a rule whose check the reviewer cannot apply is this file's version of a no-op.
