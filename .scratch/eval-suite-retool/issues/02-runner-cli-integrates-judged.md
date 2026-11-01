# 02: Eval runner + CLI integrate the judged pass (default both)

**What to build:** One eval command round answers each retrieval mode, then that mode's judged pass runs automatically sidecar-judged and resumable. The CLI replaces `--ragas` with `--judge none|dense|hybrid|both` (default `both`): `none` runs a deterministic-only round (no judge calls, no judged sidecar), `dense`/`hybrid` narrow judged spend, `both` judges every mode that was answered. `--mode` and `--judge` stay orthogonal (`--mode hybrid --judge both` answers and judges hybrid only). Judged-pass stop semantics map: daily-quota 429 exits 0 with a resume note (rows kept), transport failures exit non-zero. The manifest carries both pass records including exact judge-call counts.

**Blocked by:** 01 (the retooled judged suite and renamed sidecar).

**Status:** ready-for-agent

- [ ] `--judge` accepted with the four choices, defaulting to `both`; using `--ragas` is an argparse error; the old ragas wiring parameter leaves the runner surface.
- [ ] `--mode both` runs two answer passes then two judged passes (dense first, then hybrid); each mode's judged pass judges only that mode's ledger rows.
- [ ] `--judge none`: zero judge calls, no judge sidecar, no judged artifacts; round reports deterministic-only.
- [ ] Judged daily-quota stop keeps rows, prints the resume state, exits 0; judged transport failure exits non-zero; the answer pass's stop mapping is unchanged.
- [ ] Manifest records each judged pass with judge calls/retries, remaining ids on a stop, and the sidecar path; no scoring or ledger behavior changes for the deterministic pass.
