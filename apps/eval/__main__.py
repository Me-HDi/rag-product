"""`python -m apps.eval` — evaluation runs (the measurement slice, ticket 07).

`run` iterates the eval set with a named config, answering every Question
through `rag_core.pipeline.answer` (temperature 0 is pinned at the adapter) and
scoring each row deterministically. Flags: `--config` names the config the run
records everywhere (artifacts are per-(config, mode)); `--mode dense|hybrid|both`
compares retrieval strategies on the same Questions; `--judge none|dense|hybrid|both`
(default `both`) runs each answered mode's judged pass automatically after the
answer passes — `none` keeps the round deterministic-only, dense/hybrid narrow
the judged spend; `--limit N` caps the Question count for fast iteration (head
of the stable id order — deterministic, never random); `--ids-file PATH` selects
a committed id list (the day-samples; future days add ids without overlap);
`--mark-baseline` writes `results/eval/baseline.json` marking this run's
artifacts as THE official baseline-to-beat after the run.

Artifacts land under `results/eval/`: the per-Question CSV (append-only,
resumable — rows key on (financebench_id, mode) and are never rewritten), the
JSON summary beside it, the cumulative per-(config, mode) manifest carrying the
run records and request-count lower bounds — plus, whenever the judged pass
ran, the judge sidecar CSV and judged manifest per (config, mode), resumable the
same way — and the stage logs JSONL appended per run. The `rag_core.eval` module
holds every metric and the runner; this app is thin argv wiring (spec: the CLI
layer adds no separate seam).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag_core import eval as eval_module
from rag_core.config import load_config
from rag_core.logging_setup import configure_run_logging

DEFAULT_RESULTS_DIR = "results/eval"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m apps.eval",
        description="Run the eval set with a named config; write the per-Question CSV "
        "and the type-broken summary; the dense run is the stored baseline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run",
        help="Run the eval set and write the per-Question CSV.",
        description="Answer + score the eval set (or a selected id subset) per retrieval "
        "mode, appending rows to a resumable CSV. Previously scored (financebench_id, "
        "mode) rows are skipped, so reruns resume instead of re-billing.",
    )
    run.add_argument(
        "--config", default="default", help="Named config layered over the base config."
    )
    run.add_argument(
        "--mode",
        choices=("dense", "hybrid", "both"),
        default="dense",
        help="Retrieval mode for this run (dense is the baseline mode; both runs each).",
    )
    run.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the Question count (head of the stable id order) for fast iteration.",
    )
    run.add_argument(
        "--ids-file",
        default=None,
        help="Path to a committed id list (one financebench_id per line, # comments); "
        "its order is the deterministic run order.",
    )
    run.add_argument(
        "--mark-baseline",
        action="store_true",
        default=False,
        help="After the run, write results/eval/baseline.json marking THIS run's "
        "artifacts as the official baseline-to-beat.",
    )
    run.add_argument(
        "--judge",
        choices=("none", "dense", "hybrid", "both"),
        default="both",
        help="Which answered modes get the judged Answer-Verdict pass "
        "(correct/incorrect/refusal per row) after their answer pass, judging "
        "over the config's OWN eval.judge_llm endpoint and appending a "
        "per-(config, mode) judge CSV keyed by (financebench_id, mode) — "
        "resumable the same way the ledger is. none keeps the round "
        "deterministic-only "
        "(zero judge calls, no judged artifacts); dense/hybrid narrow the "
        "judged spend to one mode; both (default) judges every answered mode. "
        "A daily-quota 429 stops the judging cleanly (rows kept, resume state "
        "printed, exit stays 0); other transport failures exit non-zero.",
    )
    run.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Directory for the CSVs, summaries, manifests and stage logs.",
    )
    return parser


def run_run(args: argparse.Namespace) -> int:
    """One eval run: config-resolved pipeline answering, scoring, artifacts."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # utf-8 console on cp1252 Windows
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    configure_run_logging(results_dir / "stage_logs.jsonl")
    modes = ("dense", "hybrid") if args.mode == "both" else (args.mode,)
    config = load_config(args.config)
    outcome = eval_module.run_eval(
        config,
        modes=modes,
        ids_file=args.ids_file,
        limit=args.limit,
        results_dir=results_dir,
        mark_baseline=args.mark_baseline,
        judge=args.judge,
    )
    configure_run_logging(None)
    reasons = sorted({run["stop"]["reason"] for run in outcome["runs"]})
    for mode_run in outcome["runs"]:
        judged = mode_run.get("judge")
        if judged:
            reasons.append(judged["stop"]["reason"])
    # daily-quota 429s (answer or judged side) are normal stopping conditions
    # (rows + resume state kept); a transport or judge error the backoff could
    # not absorb leaves the run failing loudly
    return 1 if ({"transport-error", "judge-error"} & set(reasons)) else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return run_run(args)
    print(f"apps.eval {args.command}: not implemented yet — wired by a later ticket")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
