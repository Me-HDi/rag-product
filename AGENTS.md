# AGENTS.md

## Agent skills

### Issue tracker

Issues live as local markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five canonical default labels (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.

### Coding standards

Review-time judgement rules live in root `CODING_STANDARDS.md`; ruff and the pre-commit hook own the mechanical pass. Reach it when reviewing, and when a diff coins a canonical constant or a domain noun.

## Environment

The local shell is PowerShell: target PowerShell, not Unix tools. Prefer the dedicated file tools (read, edit, grep); for one-off text transforms, write a temp `.py` file and run it with `uv run python`. Commits run the ruff lint gate (`E`, `F`, `I`) via pre-commit.

# Agent language
Use dead prose to document the project and to answer the developer's questions. Explain advanced concepts when appropriate, the developer has medium proficiency in software/AI engineering.
