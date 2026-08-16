from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml
from harbor.models.job.config import JobConfig


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/jobs/persona-backtest/cursor-oauth-smoke.yaml"
SCRIPT_PATH = ROOT / "scripts/smoke_cursor_oauth.sh"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_complete_job(job_dir: Path, *, trial_name: str = "survey__fresh") -> Path:
    _write_json(
        job_dir / "result.json",
        {
            "started_at": "2026-08-17T00:00:00Z",
            "finished_at": "2026-08-17T00:01:00Z",
            "n_total_trials": 1,
            "stats": {
                "n_completed_trials": 1,
                "n_errored_trials": 0,
                "n_running_trials": 0,
                "n_pending_trials": 0,
                "n_cancelled_trials": 0,
            },
        },
    )
    trial_dir = job_dir / trial_name
    _write_json(
        trial_dir / "config.json",
        {
            "task": {
                "path": (
                    "application/tasks/"
                    "survey_price-sensitivity-hasbro-gaming-candy-land"
                )
            },
            "agent": {
                "name": "persona-cursor-cli",
                "model_name": "cursor/grok-4.6",
                "kwargs": {
                    "persona_path": (
                        "persona/datasets/matraix-persona-dev-sample/persona_0042.yaml"
                    ),
                },
            },
            "environment": {"type": "docker", "delete": False},
        },
    )
    _write_json(
        trial_dir / "result.json",
        {
            "finished_at": "2026-08-17T00:01:00Z",
            "exception_info": None,
            "agent_info": {
                "name": "persona-cursor-cli",
                "version": "2026.08.11-e8db854",
                "model_info": {"name": "grok-4.6", "provider": "cursor"},
            },
            "verifier_result": {"rewards": {"reward": 1}},
        },
    )
    _write_json(
        trial_dir / "persona_meta.json",
        {"persona_id": "0042", "agent": "persona-cursor-cli"},
    )
    output = trial_dir / "agent/cursor-cli.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "apiKeySource": "login",
                "cwd": "/workspace",
                "session_id": "smoke-session",
                "model": "grok-4.6",
                "permissionMode": "default",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_json(
        trial_dir / "agent/trajectory.json",
        {
            "schema_version": "ATIF-v1.6",
            "session_id": "smoke-session",
            "agent": {
                "name": "cursor-cli",
                "version": "2026.08.11-e8db854",
                "model_name": "cursor/grok-4.6",
            },
            "steps": [{"step_id": 1, "message": "completed"}],
        },
    )
    _write_json(
        trial_dir / "artifacts/app/output/survey_result.json",
        {
            "schemaVersion": "1.0",
            "answers": [{"questionId": "q_price_matters", "value": 3}],
            "trajectory": [
                {
                    "timestamp": "2026-08-17T00:00:30Z",
                    "actor": "persona",
                    "action": "answer_question",
                    "context": {"questionId": "q_price_matters"},
                    "outcome": {"value": 3},
                }
            ],
        },
    )
    return trial_dir


def test_cursor_oauth_smoke_config_resolves_the_pinned_grok_trial() -> None:
    config = JobConfig.model_validate(yaml.safe_load(CONFIG_PATH.read_text()))

    assert config.job_name == "cursor-oauth-persona-smoke"
    assert config.jobs_dir == Path(
        "persona-backtest-runs/cursor-oauth-smoke/jobs"
    )
    assert config.n_attempts == 1
    assert config.n_concurrent_trials == 1
    assert config.environment.type.value == "docker"
    assert config.environment.delete is False
    assert len(config.agents) == 1
    assert config.agents[0].model_dump(include={"name", "model_name", "kwargs"}) == {
        "name": "persona-cursor-cli",
        "model_name": "cursor/grok-4.6",
        "kwargs": {
            "persona_path": (
                "persona/datasets/matraix-persona-dev-sample/persona_0042.yaml"
            ),
        },
    }
    assert [task.path for task in config.tasks] == [
        Path("application/tasks/survey_price-sensitivity-hasbro-gaming-candy-land")
    ]


def test_check_only_accepts_one_complete_cursor_oauth_trial(tmp_path: Path) -> None:
    job_dir = tmp_path / "cursor-oauth-persona-smoke"
    trial_dir = _write_complete_job(job_dir)

    result = subprocess.run(
        ["bash", str(SCRIPT_PATH), "--check-only", str(job_dir)],
        cwd=ROOT,
        env={**os.environ, "HOME": str(tmp_path / "home-without-auth")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert str(trial_dir) in result.stdout


def test_check_only_rejects_api_key_auth_source(tmp_path: Path) -> None:
    job_dir = tmp_path / "cursor-oauth-persona-smoke"
    trial_dir = _write_complete_job(job_dir)
    (trial_dir / "agent/cursor-cli.txt").write_text(
        json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "apiKeySource": "env",
                "cwd": "/workspace",
                "session_id": "smoke-session",
                "model": "grok-4.6",
                "permissionMode": "default",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(SCRIPT_PATH), "--check-only", str(job_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "login auth" in result.stderr
