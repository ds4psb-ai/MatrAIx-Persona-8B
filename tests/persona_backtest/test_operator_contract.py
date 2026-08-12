from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/persona-backtest.md"
WRAPPER = ROOT / "scripts/run_persona_backtest.sh"


def _fake_uv(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    bin_dir = tmp_path / "bin"
    log_dir = tmp_path / "uv-log"
    bin_dir.mkdir()
    log_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
count_file="$FAKE_UV_LOG/count"
count=0
if [[ -f "$count_file" ]]; then
  read -r count <"$count_file"
fi
count=$((count + 1))
printf '%s\n' "$count" >"$count_file"
printf '%s\0' "$@" >"$FAKE_UV_LOG/call-$count"
phase=""
previous=""
for argument in "$@"; do
  if [[ "$previous" == "tools.persona_backtest" ]]; then
    phase="$argument"
    break
  fi
  previous="$argument"
done
if [[ "$phase" == "score" ]]; then
  exit "${FAKE_SCORE_EXIT:-0}"
fi
exit 0
""",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["FAKE_UV_LOG"] = str(log_dir)
    return log_dir, env


def _calls(log_dir: Path) -> list[list[str]]:
    count = int((log_dir / "count").read_text(encoding="utf-8"))
    calls: list[list[str]] = []
    for index in range(1, count + 1):
        raw = (log_dir / f"call-{index}").read_bytes()
        calls.append([part.decode("utf-8") for part in raw.split(b"\0") if part])
    return calls


def _invoke_wrapper(
    tmp_path: Path,
    *,
    score_exit: int = 0,
    resume: bool = False,
    include_tuning: bool = True,
) -> tuple[subprocess.CompletedProcess[str], list[list[str]], Path, Path, Path]:
    log_dir, env = _fake_uv(tmp_path)
    env["FAKE_SCORE_EXIT"] = str(score_exit)
    cases = tmp_path / "historical-cases.yaml"
    labels = tmp_path / "sealed-labels.json"
    run_dir = ROOT / "persona-backtest-runs" / f"operator-{tmp_path.name}"
    cases.write_text("cases fixture\n", encoding="utf-8")
    labels.write_text('{"sealed": true}\n', encoding="utf-8")
    if resume:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "manifest.json").write_text("{}\n", encoding="utf-8")

    command = [
        "bash",
        str(WRAPPER),
        "--cases",
        str(cases),
        "--labels",
        str(labels),
        "--run-dir",
        str(run_dir),
    ]
    if include_tuning:
        command.extend(["--seed", "17", "--concurrency", "3"])
    if resume:
        command.append("--resume")
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed, _calls(log_dir), cases, labels, run_dir


def _phase(call: list[str]) -> str:
    module_index = call.index("tools.persona_backtest")
    return call[module_index + 1]


def test_wrapper_runs_three_no_sync_phases_and_isolates_labels(
    tmp_path: Path,
) -> None:
    completed, calls, cases, labels, run_dir = _invoke_wrapper(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert [_phase(call) for call in calls] == ["prepare", "run", "score"]
    assert all(
        call[:5] == ["run", "--no-sync", "python", "-m", "tools.persona_backtest"]
        for call in calls
    )
    prepare, run, score = calls
    assert prepare == [
        "run",
        "--no-sync",
        "python",
        "-m",
        "tools.persona_backtest",
        "prepare",
        "--cases",
        str(cases),
        "--labels",
        str(labels),
        "--run-dir",
        str(run_dir),
        "--seed",
        "17",
        "--concurrency",
        "3",
    ]
    assert run == [
        "run",
        "--no-sync",
        "python",
        "-m",
        "tools.persona_backtest",
        "run",
        "--run-dir",
        str(run_dir),
    ]
    assert str(labels) not in run
    assert "--labels" not in run
    assert score == [
        "run",
        "--no-sync",
        "python",
        "-m",
        "tools.persona_backtest",
        "score",
        "--run-dir",
        str(run_dir),
        "--labels",
        str(labels),
        "--report",
        str(run_dir / "report.json"),
    ]


@pytest.mark.parametrize("score_exit", [0, 2, 3])
def test_wrapper_preserves_score_exit_code(tmp_path: Path, score_exit: int) -> None:
    completed, calls, *_ = _invoke_wrapper(tmp_path, score_exit=score_exit)

    assert completed.returncode == score_exit
    assert [_phase(call) for call in calls] == ["prepare", "run", "score"]


def test_resume_reuses_manifest_and_only_passes_resume_to_run(tmp_path: Path) -> None:
    completed, calls, _, labels, _ = _invoke_wrapper(
        tmp_path, score_exit=2, resume=True
    )

    assert completed.returncode == 2
    assert [_phase(call) for call in calls] == ["run", "score"]
    run, score = calls
    assert run[-1] == "--resume"
    assert "--resume" not in score
    assert str(labels) not in run


def test_wrapper_applies_documented_seed_and_concurrency_defaults(
    tmp_path: Path,
) -> None:
    completed, calls, *_ = _invoke_wrapper(tmp_path, include_tuning=False)

    assert completed.returncode == 0
    prepare = calls[0]
    assert prepare[prepare.index("--seed") + 1] == "20260813"
    assert prepare[prepare.index("--concurrency") + 1] == "4"


def test_operator_guide_names_real_contract_and_all_local_links_exist() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    for required in (
        "/Users/ted/matraix-lab",
        "3202a0bf6134776735c4ab4d50de79be8c6a5e8b",
        "MatrAIx2026/MatrAIx_Persona_1M",
        "74f1edf9c9d024e6d3e412c3fda0efccfb2029c7",
        "999,847",
        "scripts/setup_persona_lab.sh",
        "scripts/smoke_codex_oauth.sh",
        "tools.persona_backtest prepare",
        "tools.persona_backtest run",
        "tools.persona_backtest score",
        "matched",
        "shuffled",
        "none",
        "decision",
        "imputation",
        "Shannon",
        "effective choice count",
        "Brier",
        "log loss",
        "calibration error",
        "Stage A",
        "Stage B",
        "PASS (0)",
        "HOLD (2)",
        "FAIL (3)",
        "8.3 billion",
        "not an 8B-parameter model",
    ):
        assert required in text

    for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", text):
        if "://" in target or target.startswith("#"):
            continue
        local = target.split("#", 1)[0]
        assert (GUIDE.parent / local).resolve().exists(), target


def test_readme_links_operator_guide_once() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        text.count("[Codex OAuth persona backtest lab](docs/persona-backtest.md)") == 1
    )


def test_design_and_plan_match_the_installed_runtime() -> None:
    paths = (
        ROOT / "docs/superpowers/specs/2026-08-13-codex-oauth-persona-lab-design.md",
        ROOT / "docs/superpowers/plans/2026-08-13-codex-oauth-persona-lab.md",
    )
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert "MatrAIx2026/MatrAIx_Persona_1M_Public_Release" not in combined
    assert "uv run python" not in combined
    assert "uv run pytest" not in combined
    assert "uv run harbor" not in combined
    assert '"environment": {"type": "docker", "delete": True}' not in combined
    assert "delete: true" not in paths[0].read_text(encoding="utf-8")
    assert "application/tasks/survey_price-sensitivity-hasbro-gaming-candy-land" in (
        paths[0].read_text(encoding="utf-8")
    )
