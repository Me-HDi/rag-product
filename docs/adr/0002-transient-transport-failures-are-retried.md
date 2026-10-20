# Transient transport failures (burst 429 rate limits, upstream 5xx flicker) are retried, not fatal

Provider transports fail in two very different ways: burst rate limits (429 — try again in a few seconds) and upstream instability (408/425/500/502/503/504 — the host flaked; a fresh identical request may simply succeed). Observed live during ticket 06 acceptance (20 Oct 2026): two of four generation attempts against the OpenRouter→NVIDIA `nemotron-3.5-super-vl` route died with upstream `502 "Failed to generate completions"`, burning operator-hand retries instead of programmatic ones. Upcoming eval runs (74 Questions × ≥2 retrieval modes) plus ragas judging make per-row fragility a survey-integrity risk: one flaky 502 would kill a question instead of costing a few seconds.

## Status

accepted

## Considered Options

- **Spec letter (retry 429 only)** — a 5xx is not a rate limit, so it raised immediately; simplest and cheapest in request budget, but eval rows stay hostage to hosting flake; rejected.
- **Retry every failure** — hides real client errors (mis-shaped payload, auth) behind retries and wastes daily quota; rejected.
- **Chosen: classify, retry only the transient class** — burst 429 plus 408/425/5xx retry with the existing exponential backoff (2s, 4s, 8s…, capped 30s) on one shared config `retries` budget; client errors and the daily-quota 429 (detail carries `per-day` — only a reset can succeed) raise immediately.

## Consequences

- The classification lives in ONE function, `rag_core.embeddings.should_retry`, consumed by both the embeddings and chat adapters (and the reranker route reads the same transport seam if it goes live) — a future provider change re-tunes policy in one place.
- Worst-case cost per chat/embed call is `retries` extra requests, bounded by config (`serving.llm.retries: 3`, embeddings 5) — quota burn is explicit and small.
- Re-sends are safe by construction: temperature-0 completions have no side effects, embedding batch calls are pure functions whose results cache on success.
- The milestone spec's letter ("rate-limit responses trigger retry/backoff") is thereby AMENDED by this record: retry now covers "rate-limit AND transient-upstream responses". The spec text itself is left untouched; this ADR is the authority for the delta.
