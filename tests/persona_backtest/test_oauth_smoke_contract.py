from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from harbor.models.job.config import JobConfig


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/jobs/persona-backtest/oauth-smoke.yaml"
SCRIPT_PATH = ROOT / "scripts/smoke_codex_oauth.sh"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_complete_job(job_dir: Path, *, trial_name: str = "survey__fresh") -> Path:
    _write_json(
        job_dir / "result.json",
        {
            "started_at": "2026-08-13T00:00:00Z",
            "finished_at": "2026-08-13T00:01:00Z",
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
                "name": "persona-codex",
                "model_name": "openai/gpt-5.6-sol",
                "kwargs": {
                    "persona_path": (
                        "persona/datasets/matraix-persona-dev-sample/persona_0042.yaml"
                    ),
                    "version": "0.145.0",
                    "reasoning_effort": "ultra",
                },
            },
            "environment": {"type": "docker", "delete": False},
        },
    )
    _write_json(
        trial_dir / "result.json",
        {
            "finished_at": "2026-08-13T00:01:00Z",
            "exception_info": None,
            "agent_info": {
                "name": "persona-codex",
                "version": "0.145.0",
                "model_info": {"name": "gpt-5.6-sol", "provider": "openai"},
            },
            "verifier_result": {"rewards": {"reward": 1}},
        },
    )
    _write_json(
        trial_dir / "persona_meta.json",
        {"persona_id": "0042", "agent": "persona-codex"},
    )
    codex_output = trial_dir / "agent/codex.txt"
    codex_output.parent.mkdir(parents=True, exist_ok=True)
    codex_output.write_text('{"type":"thread.started"}\n', encoding="utf-8")
    _write_json(
        trial_dir / "agent/trajectory.json",
        {
            "schema_version": "ATIF-v1.7",
            "session_id": "smoke-session",
            "agent": {
                "name": "codex",
                "version": "0.145.0",
                "model_name": "gpt-5.6-sol",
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
                    "timestamp": "2026-08-13T00:00:30Z",
                    "actor": "persona",
                    "action": "answer_question",
                    "context": {"questionId": "q_price_matters"},
                    "outcome": {"value": 3},
                }
            ],
        },
    )
    return trial_dir


def test_oauth_smoke_config_resolves_the_pinned_codex_trial() -> None:
    """Catch drift to a different task, persona, model, CLI, or execution mode."""
    config = JobConfig.model_validate(yaml.safe_load(CONFIG_PATH.read_text()))

    assert config.job_name == "codex-oauth-persona-smoke"
    assert config.jobs_dir == Path("persona-backtest-runs/oauth-smoke/jobs")
    assert config.n_attempts == 1
    assert config.n_concurrent_trials == 1
    assert config.timeout_multiplier == 1.0
    assert config.agent_setup_timeout_multiplier == 3.0
    assert config.environment.type.value == "docker"
    assert config.environment.delete is False
    assert len(config.agents) == 1
    assert config.agents[0].model_dump(include={"name", "model_name", "kwargs"}) == {
        "name": "persona-codex",
        "model_name": "openai/gpt-5.6-sol",
        "kwargs": {
            "persona_path": (
                "persona/datasets/matraix-persona-dev-sample/persona_0042.yaml"
            ),
            "version": "0.145.0",
            "reasoning_effort": "ultra",
        },
    }
    assert [task.path for task in config.tasks] == [
        Path("application/tasks/survey_price-sensitivity-hasbro-gaming-candy-land")
    ]


def test_check_only_accepts_one_complete_oauth_trial(tmp_path: Path) -> None:
    """Catch a checker that cannot validate the real Harbor output contract."""
    job_dir = tmp_path / "codex-oauth-persona-smoke"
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
    assert result.stdout.strip() == f"OAuth smoke verified: {trial_dir}"


@pytest.mark.parametrize(
    "defect",
    [
        "job_unfinished",
        "job_not_completed",
        "trial_unfinished",
        "exception_info",
        "exception_file",
        "reward_zero",
        "wrong_agent",
        "wrong_model",
        "wrong_persona",
        "wrong_version",
        "wrong_reasoning",
        "wrong_environment",
        "wrong_task",
        "wrong_saved_version",
        "wrong_saved_model",
        "missing_persona_meta",
        "wrong_persona_meta",
        "empty_codex_output",
        "missing_agent_trajectory",
        "wrong_trajectory_version",
        "wrong_trajectory_model",
        "empty_agent_steps",
        "missing_survey",
        "empty_answers",
        "empty_survey_trajectory",
        "ambiguous_trials",
    ],
)
def test_check_only_rejects_incomplete_or_drifted_oauth_output(
    tmp_path: Path, defect: str
) -> None:
    """Catch false greens from incomplete work or a drifted Codex invocation."""
    job_dir = tmp_path / "codex-oauth-persona-smoke"
    trial_dir = _write_complete_job(job_dir)
    job_result_path = job_dir / "result.json"
    config_path = trial_dir / "config.json"
    trial_result_path = trial_dir / "result.json"
    persona_meta_path = trial_dir / "persona_meta.json"
    codex_path = trial_dir / "agent/codex.txt"
    trajectory_path = trial_dir / "agent/trajectory.json"
    survey_path = trial_dir / "artifacts/app/output/survey_result.json"

    if defect == "job_unfinished":
        payload = _read_json(job_result_path)
        payload["finished_at"] = None
        _write_json(job_result_path, payload)
    elif defect == "job_not_completed":
        payload = _read_json(job_result_path)
        payload["stats"]["n_completed_trials"] = 0  # type: ignore[index]
        _write_json(job_result_path, payload)
    elif defect == "trial_unfinished":
        payload = _read_json(trial_result_path)
        payload["finished_at"] = None
        _write_json(trial_result_path, payload)
    elif defect == "exception_info":
        payload = _read_json(trial_result_path)
        payload["exception_info"] = {"exception_type": "RuntimeError"}
        _write_json(trial_result_path, payload)
    elif defect == "exception_file":
        (trial_dir / "exception.txt").write_text("failure", encoding="utf-8")
    elif defect == "reward_zero":
        payload = _read_json(trial_result_path)
        payload["verifier_result"]["rewards"]["reward"] = 0  # type: ignore[index]
        _write_json(trial_result_path, payload)
    elif defect in {
        "wrong_agent",
        "wrong_model",
        "wrong_persona",
        "wrong_version",
        "wrong_reasoning",
        "wrong_environment",
        "wrong_task",
    }:
        payload = _read_json(config_path)
        agent = payload["agent"]  # type: ignore[assignment]
        if defect == "wrong_agent":
            agent["name"] = "codex"  # type: ignore[index]
        elif defect == "wrong_model":
            agent["model_name"] = "openai/gpt-5.6"  # type: ignore[index]
        elif defect == "wrong_persona":
            agent["kwargs"]["persona_path"] = "persona_0001.yaml"  # type: ignore[index]
        elif defect == "wrong_version":
            agent["kwargs"]["version"] = "latest"  # type: ignore[index]
        elif defect == "wrong_reasoning":
            agent["kwargs"]["reasoning_effort"] = "high"  # type: ignore[index]
        elif defect == "wrong_environment":
            payload["environment"] = {"type": "docker", "delete": True}
        else:
            payload["task"] = {
                "path": "application/tasks/example-survey_product-feedback"
            }
        _write_json(config_path, payload)
    elif defect in {"wrong_saved_version", "wrong_saved_model"}:
        payload = _read_json(trial_result_path)
        if defect == "wrong_saved_version":
            payload["agent_info"]["version"] = "0.144.0"  # type: ignore[index]
        else:
            payload["agent_info"]["model_info"]["name"] = "gpt-5.6"  # type: ignore[index]
        _write_json(trial_result_path, payload)
    elif defect == "missing_persona_meta":
        persona_meta_path.unlink()
    elif defect == "wrong_persona_meta":
        _write_json(persona_meta_path, {"persona_id": "0001", "agent": "codex"})
    elif defect == "empty_codex_output":
        codex_path.write_text("", encoding="utf-8")
    elif defect == "missing_agent_trajectory":
        trajectory_path.unlink()
    elif defect in {
        "wrong_trajectory_version",
        "wrong_trajectory_model",
        "empty_agent_steps",
    }:
        payload = _read_json(trajectory_path)
        if defect == "wrong_trajectory_version":
            payload["agent"]["version"] = "unknown"  # type: ignore[index]
        elif defect == "wrong_trajectory_model":
            payload["agent"]["model_name"] = "gpt-5.6"  # type: ignore[index]
        else:
            payload["steps"] = []
        _write_json(trajectory_path, payload)
    elif defect == "missing_survey":
        survey_path.unlink()
    elif defect in {"empty_answers", "empty_survey_trajectory"}:
        payload = _read_json(survey_path)
        payload["answers" if defect == "empty_answers" else "trajectory"] = []
        _write_json(survey_path, payload)
    else:
        _write_complete_job(job_dir, trial_name="survey__second")

    result = subprocess.run(
        ["bash", str(SCRIPT_PATH), "--check-only", str(job_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0, defect
    assert result.stderr.strip(), defect


def test_live_mode_injects_current_auth_archives_prior_and_runs_harbor(
    tmp_path: Path,
) -> None:
    """Catch token fallback, destructive cleanup, or a bypassed Harbor consumer."""
    lab = tmp_path / "lab"
    script = lab / "scripts/smoke_codex_oauth.sh"
    config = lab / "configs/jobs/persona-backtest/oauth-smoke.yaml"
    script.parent.mkdir(parents=True)
    config.parent.mkdir(parents=True)
    shutil.copy2(SCRIPT_PATH, script)
    config.write_text("fixture config\n", encoding="utf-8")

    home = tmp_path / "home"
    auth = home / ".codex/auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text("{}\n", encoding="utf-8")

    jobs_parent = lab / "persona-backtest-runs/oauth-smoke/jobs"
    old_job = jobs_parent / "codex-oauth-persona-smoke"
    old_job.mkdir(parents=True)
    (old_job / "prior-run.txt").write_text("preserve me", encoding="utf-8")

    fresh_job = tmp_path / "fresh-job"
    fresh_trial = _write_complete_job(fresh_job)
    capture = tmp_path / "capture"
    capture.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" >"$CAPTURE_DIR/args"
printf '%s\\n' "$PWD" >"$CAPTURE_DIR/pwd"
printf '%s\\n' "$CODEX_FORCE_AUTH_JSON" >"$CAPTURE_DIR/force-auth"
printf '%s\\n' "$CODEX_AUTH_JSON_PATH" >"$CAPTURE_DIR/auth-path"
if [ "${OPENAI_API_KEY+x}" = x ]; then
  printf 'OPENAI_API_KEY was not unset\\n' >&2
  exit 91
fi
destination="$PWD/persona-backtest-runs/oauth-smoke/jobs/codex-oauth-persona-smoke"
mkdir -p "$destination"
cp -R "$FAKE_FRESH_JOB"/. "$destination"/
""",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    result = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env={
            **os.environ,
            "HOME": str(home),
            "OPENAI_API_KEY": "must-be-removed",
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "CAPTURE_DIR": str(capture),
            "FAKE_FRESH_JOB": str(fresh_job),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (capture / "args").read_text(encoding="utf-8").splitlines() == [
        "run",
        "--no-sync",
        "harbor",
        "run",
        "-c",
        "configs/jobs/persona-backtest/oauth-smoke.yaml",
        "--yes",
    ]
    assert (capture / "pwd").read_text(encoding="utf-8").strip() == str(lab)
    assert (capture / "force-auth").read_text(encoding="utf-8").strip() == "1"
    assert (capture / "auth-path").read_text(encoding="utf-8").strip() == str(auth)

    archives = sorted(jobs_parent.glob("codex-oauth-persona-smoke.previous-*"))
    assert len(archives) == 1
    assert (archives[0] / "prior-run.txt").read_text(encoding="utf-8") == "preserve me"
    assert (old_job / fresh_trial.relative_to(fresh_job) / "result.json").is_file()
