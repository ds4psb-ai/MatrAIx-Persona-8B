"""Command-line glue for preparing, running, and scoring persona backtests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tools.persona_backtest import prepare as prepare_module
from tools.persona_backtest import runner as runner_module
from tools.persona_backtest import scoring as scoring_module
from tools.persona_backtest.models import REPO_ROOT


DEFAULT_SEED = 20260813


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.persona_backtest",
        description="Run blind, controlled MatrAIx persona backtests.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_parser = commands.add_parser(
        "prepare", help="validate sealed inputs and materialize label-free jobs"
    )
    prepare_parser.add_argument("--cases", required=True, type=Path)
    prepare_parser.add_argument("--labels", required=True, type=Path)
    prepare_parser.add_argument("--run-dir", required=True, type=Path)
    prepare_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare_parser.add_argument("--concurrency", type=int, default=1)

    run_parser = commands.add_parser(
        "run", help="execute prepared jobs through Harbor and Codex OAuth"
    )
    run_parser.add_argument("--run-dir", required=True, type=Path)
    run_parser.add_argument("--resume", action="store_true")

    score_parser = commands.add_parser(
        "score", help="join sealed labels and emit a PASS/HOLD/FAIL report"
    )
    score_parser.add_argument("--run-dir", required=True, type=Path)
    score_parser.add_argument("--labels", required=True, type=Path)
    score_parser.add_argument("--report", type=Path)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> int:
    """Execute one CLI command and return its process exit code."""
    args = build_parser().parse_args(argv)
    root = Path(repo_root)

    if args.command == "prepare":
        manifest = prepare_module.prepare_run(
            cases_path=args.cases,
            labels_path=args.labels,
            run_dir=args.run_dir,
            seed=args.seed,
            concurrency=args.concurrency,
            repo_root=root,
        )
        _print_summary(
            {
                "command": "prepare",
                "experiment_id": manifest.experiment_id,
                "jobs": len(manifest.jobs),
                "run_dir": str(args.run_dir),
                "status": "prepared",
            }
        )
        return 0

    if args.command == "run":
        exit_code = runner_module.run_jobs(
            run_dir=args.run_dir,
            resume=args.resume,
            repo_root=root,
        )
        _print_summary(
            {
                "command": "run",
                "exit_code": exit_code,
                "run_dir": str(args.run_dir),
                "status": "completed" if exit_code == 0 else "failed",
            }
        )
        return exit_code

    report_path = args.report or args.run_dir / "report.json"
    report = scoring_module.score_run(
        run_dir=args.run_dir,
        labels_path=args.labels,
        report_path=report_path,
        repo_root=root,
    )
    _print_summary(
        {
            "claim_allowed": report.claim_allowed,
            "command": "score",
            "exit_code": report.exit_code,
            "report": str(report_path),
            "status": report.status,
        }
    )
    return report.exit_code


def _print_summary(payload: dict[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))


__all__ = ["DEFAULT_SEED", "build_parser", "main"]
