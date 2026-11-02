# 02: Eval runner + CLI integrate the judged pass (default both)

**What to build:** One eval command round answers each retrieval mode, then that mode's judged pass runs automatically sidecar-judged and resumable. The CLI replaces `--ragas` with `--judge none|dense|hybrid|both` (default `both`): `none` runs a deterministic-only round (no judge calls, no judged sidecar), `dense`/`hybrid` narrow judged spend, `both` judges every mode that was answered. `--mode` and `--judge` stay orthogonal (`--mode hybrid --judge both` answers and judges hybrid only). Judged-pass stop semantics map: daily-quota 429 exits 0 with a resume note (rows kept), transport failures exit non-zero. The manifest carries both pass records including exact judge-call counts.

**Blocked by:** 01 (the retooled judged suite and renamed sidecar).

**Status:** resolved

- [x] `--judge` accepted with the four choices, defaulting to `both`; using `--ragas` is an argparse error; the old ragas wiring parameter leaves the runner surface.
- [x] `--mode both` runs two answer passes then two judged passes (dense first, then hybrid); each mode's judged pass judges only that mode's ledger rows.
- [x] `--judge none`: zero judge calls, no judge sidecar, no judged artifacts; round reports deterministic-only.
- [x] Judged daily-quota stop keeps rows, prints the resume state, exits 0; judged transport failure exits non-zero; the answer pass's stop mapping is unchanged.
- [x] Manifest records each judged pass with judge calls/retries, remaining ids on a stop, and the sidecar path; no scoring or ledger behavior changes for the deterministic pass.

## Comments

### 01 Nov 2026 — implemented on `feat/retool-02-judged-integration` (agent worktree `retool-02`)

Built test-first (TDD: the seam tests went red first, then the rail went green). Where each behavior lives:

- The judged rail lives entirely in `src/rag_core/eval.py`: `JUDGE_CHOICES` + `JUDGED_MODES` (choice → judged-modes map: none=(), dense=("dense",), hybrid=("hybrid",), both=("dense","hybrid")) and `run_eval(judge="both")` replacing the `ragas: bool` seam param. The choice is validated `ValueError`-style BEFORE any round work (a bad choice answers nothing); the judged loop calls `judging.run_judge` per mode AFTER every answer pass — modes in `--mode` order, so `--mode both` = two answer passes then two judged passes, dense before hybrid — and only for the intersection of answered modes and `JUDGED_MODES[judge]` (orthogonality: `--mode hybrid --judge both` judges hybrid only; `--mode both --judge dense` judges dense only). The judged pass record rides on the run outcome under `runs[i]["judge"]` (the ticket-01 deliberately-left-behind key `["ragas"]` renamed with the seam).
- `apps/eval/__main__.py`: `--judge` (four choices, default both) replaced `--ragas` end to end — argparse (passing `--ragas` becomes an argparse error), the flag's help text (names the three judged metrics, the judge-sidecar/resume contract, the at-quota clean stop), and the exit mapping (unchanged rule, now reading judged stop reasons off `runs[i]["judge"]`). The module docstring documents the automatic rail.
- Judged stop semantics verified both at the CLI (daily-quota-429 → 0; transport-error/judge-error → 1) and at the runner seam (rows kept, remaining ids recorded in the judged manifest, resume note printed with the remaining rows spelled out). The deterministic pass's stop mapping/prints are unchanged — its tests pass pinned to `judge="none"`.
- `--mark-baseline` now marks AFTER the judged passes, so a marked round's baseline snapshot reads the summary holding its judged block. Marker SHAPE unchanged (ticket 05 re-points it).

Notes for tickets 03/04:

- **Hook point for the report (ticket 03):** in `run_eval`, the judged loop `if judged_wants: for mode, outcome in zip(modes, outcomes): if mode in judged_wants: outcome["judge"] = judging.run_judge(...)`. The report write per (config, mode) should hang right there (the ledger + sidecar for that mode are both complete the moment each `run_judge` returns); the report path should join the run record beside `csv`/`summary`/`manifest` the way `_run_mode` does.
- **Summary shapes a `--judge none` round vs a judged round differ** (the judged block is merged into `<config>_<mode>_summary.json` only by `judging.run_judge` — a none round rewrites the summary WITHOUT a `judge` key). Ticket 04's CSV/console renderers and any JSON consumer must tolerate both shapes; the JSON judged key is already `judge` (per ticket 01's rekey), and the judged console lines printed inside `run_judge` (`format_judge_summary` + the two STOP notes) are the "second judged console block" ticket 04 kills — keep the STOP/resume phrasing when it moves.
- **"The manifest carries both pass records"** is satisfied by the manifest PAIR: the base manifest `<config>_<mode>_manifest.json` (deterministic record, written by `_run_mode` before judging runs) and the judged manifest `<config>_<mode>_judge_manifest.json` (judged record: `judge_calls`/`judge_retries` exact per pass, `remaining_fids`, `csv` = sidecar path, `judge_summary` in the record-with-summary form). Nothing writes the judged record into the base manifest.
- **Count semantics** for the passed records: engine counters are per judged pass (a fresh engine per `run_judge` call), and `judge_calls` counts attempts (the errored attempt of a stopping row counts; tests model this with the FakeJudge's score-call counting).
- **Every `run_eval` call site must now state its judged intent** — the default is the judged rail ON (`both`). The deterministic-pass tests pin `judge="none"` explicitly (`run_dense` helper + the 5 direct call sites in test_eval.py); live CLI defaults to both. A config without a usable `eval.judge_llm` under a judged rail fails loudly at judged-engine construction — AFTER the deterministic pass completed and kept the ledger (no eager validation: a fully-judged resumable pass with zero todo rows must succeed without ever building the engine, so rerunning after a resume stays keyless-tolerant).
- Tests: 364 → 369 (+5: the `--mode both` pass ordering through event-recording `ModeAnswer`/`EventJudge` fakes, `--judge dense` narrowing, `--judge none` deterministic-only, the judged-default fail-loud without a judge block, unknown-judge rejection before answering) plus AC5 judged-manifest assertions on the quota-stop test and the CLI `--judge` tests replacing the `--ragas` ones. Suite fully green, ruff clean, all offline.
