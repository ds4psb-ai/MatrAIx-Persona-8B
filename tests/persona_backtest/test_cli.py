from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools.persona_backtest import cli
from tools.persona_backtest import prepare as prepare_module
from tools.persona_backtest import runner as runner_module
from tools.persona_backtest import scoring as scoring_module


def _summary(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    return json.loads(capsys.readouterr().out)


def test_prepare_uses_defaults_and_prints_machine_readable_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, object]] = []

    def fake_prepare_run(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(
            experiment_id="historical-blind", jobs=(1, 2, 3, 4, 5, 6)
        )

    monkeypatch.setattr(prepare_module, "prepare_run", fake_prepare_run)
    run_dir = tmp_path / "runs" / "trial-a"

    exit_code = cli.main(
        [
            "prepare",
            "--cases",
            "inputs/cases.yaml",
            "--labels",
            "sealed/labels.json",
            "--run-dir",
            str(run_dir),
        ],
        repo_root=tmp_path,
    )

    assert exit_code == 0
    assert calls == [
        {
            "cases_path": Path("inputs/cases.yaml"),
            "labels_path": Path("sealed/labels.json"),
            "run_dir": run_dir,
            "seed": 20260813,
            "concurrency": 1,
            "repo_root": tmp_path,
        }
    ]
    assert _summary(capsys) == {
        "command": "prepare",
        "experiment_id": "historical-blind",
        "jobs": 6,
        "run_dir": str(run_dir),
        "status": "prepared",
    }


def test_prepare_forwards_seed_and_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: dict[str, object] = {}

    def fake_prepare_run(**kwargs: object) -> SimpleNamespace:
        observed.update(kwargs)
        return SimpleNamespace(experiment_id="experiment", jobs=())

    monkeypatch.setattr(prepare_module, "prepare_run", fake_prepare_run)

    assert (
        cli.main(
            [
                "prepare",
                "--cases",
                "cases.yaml",
                "--labels",
                "labels.json",
                "--run-dir",
                "runs/experiment",
                "--seed",
                "41",
                "--concurrency",
                "7",
            ],
            repo_root=tmp_path,
        )
        == 0
    )

    assert observed["seed"] == 41
    assert observed["concurrency"] == 7
    assert observed["repo_root"] == tmp_path
    assert _summary(capsys)["jobs"] == 0


@pytest.mark.parametrize(
    ("runner_exit", "expected_status"),
    [(0, "completed"), (17, "failed")],
)
def test_run_forwards_resume_and_preserves_runner_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runner_exit: int,
    expected_status: str,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_run_jobs(**kwargs: object) -> int:
        calls.append(kwargs)
        return runner_exit

    monkeypatch.setattr(runner_module, "run_jobs", fake_run_jobs)
    run_dir = tmp_path / "runs" / "trial-a"

    exit_code = cli.main(
        ["run", "--run-dir", str(run_dir), "--resume"],
        repo_root=tmp_path,
    )

    assert exit_code == runner_exit
    assert calls == [{"run_dir": run_dir, "resume": True, "repo_root": tmp_path}]
    assert _summary(capsys) == {
        "command": "run",
        "exit_code": runner_exit,
        "run_dir": str(run_dir),
        "status": expected_status,
    }


def test_run_rejects_labels_instead_of_forwarding_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called = False

    def fake_run_jobs(**kwargs: object) -> int:
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(runner_module, "run_jobs", fake_run_jobs)

    with pytest.raises(SystemExit) as raised:
        cli.main(
            [
                "run",
                "--run-dir",
                "runs/trial-a",
                "--labels",
                "sealed/labels.json",
            ],
            repo_root=tmp_path,
        )

    assert raised.value.code == 2
    assert not called
    assert "unrecognized arguments: --labels" in capsys.readouterr().err


def test_score_defaults_report_and_returns_gate_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, object]] = []

    def fake_score_run(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(status="HOLD", exit_code=2, claim_allowed=False)

    monkeypatch.setattr(scoring_module, "score_run", fake_score_run)
    run_dir = tmp_path / "runs" / "trial-a"

    exit_code = cli.main(
        [
            "score",
            "--run-dir",
            str(run_dir),
            "--labels",
            "sealed/labels.json",
        ],
        repo_root=tmp_path,
    )

    assert exit_code == 2
    assert calls == [
        {
            "run_dir": run_dir,
            "labels_path": Path("sealed/labels.json"),
            "report_path": run_dir / "report.json",
            "repo_root": tmp_path,
        }
    ]
    assert _summary(capsys) == {
        "claim_allowed": False,
        "command": "score",
        "exit_code": 2,
        "report": str(run_dir / "report.json"),
        "status": "HOLD",
    }


def test_score_forwards_explicit_report_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: dict[str, object] = {}

    def fake_score_run(**kwargs: object) -> SimpleNamespace:
        observed.update(kwargs)
        return SimpleNamespace(status="PASS", exit_code=0, claim_allowed=True)

    monkeypatch.setattr(scoring_module, "score_run", fake_score_run)
    report_path = tmp_path / "reports" / "decision.json"

    assert (
        cli.main(
            [
                "score",
                "--run-dir",
                "runs/trial-a",
                "--labels",
                "labels.json",
                "--report",
                str(report_path),
            ],
            repo_root=tmp_path,
        )
        == 0
    )

    assert observed["report_path"] == report_path
    assert _summary(capsys)["report"] == str(report_path)


def test_malformed_integer_uses_argparse_exit_semantics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(
            [
                "prepare",
                "--cases",
                "cases.yaml",
                "--labels",
                "labels.json",
                "--run-dir",
                "runs/trial-a",
                "--seed",
                "not-an-int",
            ],
            repo_root=tmp_path,
        )

    assert raised.value.code == 2
    assert "invalid int value" in capsys.readouterr().err


def test_module_entrypoint_exposes_all_commands() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "tools.persona_backtest", "--help"],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "{prepare,run,score}" in completed.stdout
