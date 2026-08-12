from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools.persona_backtest.runner import run_jobs
from tools.persona_backtest.provenance import validate_run_provenance


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCK = json.loads(
    (PROJECT_ROOT / "configs/persona-backtest/lock.json").read_text(encoding="utf-8")
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _task_digest(task_dir: Path) -> str:
    entries = []
    for path in sorted(item for item in task_dir.rglob("*") if item.is_file()):
        data = path.read_bytes()
        entries.append(
            {
                "path": path.relative_to(task_dir).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    return hashlib.sha256(
        json.dumps(
            entries,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _materialize_run(
    repo: Path,
    *,
    job_count: int = 2,
    run_relative: Path = Path("persona-backtest-runs/fixture"),
) -> Path:
    lock_path = repo / "configs/persona-backtest/lock.json"
    _write_json(lock_path, LOCK)
    run_dir = repo / run_relative
    jobs_relative = run_relative / "jobs"
    jobs: list[dict[str, object]] = []
    for index in range(job_count):
        case_id = f"case-{index}"
        arm = "none"
        job_name = f"fixture__{case_id}__{arm}"
        task_path = run_dir / "tasks" / case_id
        task_path.mkdir(parents=True, exist_ok=True)
        (task_path / "instruction.md").write_text(
            f"Choose for {case_id}.\n", encoding="utf-8"
        )
        config_path = run_dir / "configs" / f"{case_id}.{arm}.yaml"
        config = {
            "job_name": job_name,
            "jobs_dir": jobs_relative.as_posix(),
            "n_attempts": 2,
            "n_concurrent_trials": 1,
            "environment": {"type": "docker", "delete": False},
            "agents": [
                {
                    "name": "codex",
                    "model_name": "openai/gpt-5.6-sol",
                    "kwargs": {
                        "version": "0.145.0",
                        "reasoning_effort": "ultra",
                    },
                }
            ],
            "tasks": [{"path": (run_relative / "tasks" / case_id).as_posix()}],
        }
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        config_relative = config_path.relative_to(repo)
        jobs.append(
            {
                "case_id": case_id,
                "arm": arm,
                "donor_case_id": None,
                "job_name": job_name,
                "jobs_dir": jobs_relative.as_posix(),
                "task_path": (run_relative / "tasks" / case_id).as_posix(),
                "task_sha256": _task_digest(task_path),
                "config_path": config_relative.as_posix(),
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "expected_trials": 2,
                "persona_paths": [],
            }
        )

    _write_json(
        run_dir / "manifest.json",
        {
            "schema_version": "1.0",
            "experiment_id": "fixture",
            "pins": LOCK,
            "seed": 20260813,
            "concurrency": 1,
            "label_sha256": "a" * 64,
            "jobs": jobs,
        },
    )
    return run_dir


def _job_from_command(repo: Path, command: list[str]) -> tuple[dict[str, Any], Path]:
    config = yaml.safe_load((repo / command[-2]).read_text(encoding="utf-8"))
    job_dir = repo / config["jobs_dir"] / config["job_name"]
    return config, job_dir


def _prepared_config_for_job(job_dir: Path) -> dict[str, Any]:
    run_dir = job_dir.parent.parent
    for config_path in (run_dir / "configs").glob("*.yaml"):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config["job_name"] == job_dir.name:
            return config
    raise AssertionError(f"missing prepared config for {job_dir}")


def _write_complete_job(job_dir: Path, *, expected_trials: int = 2) -> None:
    config = _prepared_config_for_job(job_dir)
    repo_root = job_dir.parent
    for _ in Path(config["jobs_dir"]).parts:
        repo_root = repo_root.parent
    job_id = f"job-{job_dir.name}"
    task_path = config["tasks"][0]["path"]
    task_checksum = hashlib.sha256(task_path.encode()).hexdigest()
    expanded_agents = [
        agent for agent in config["agents"] for _ in range(config["n_attempts"])
    ]
    assert len(expanded_agents) == expected_trials
    _write_json(job_dir / "config.json", config)
    _write_json(
        job_dir / "lock.json",
        {
            "schema_version": 1,
            "trials": [
                {
                    "task": {
                        "path": task_path,
                        "digest": f"sha256:{task_checksum}",
                    },
                    "agent": agent,
                    "environment": config["environment"],
                    "verifier": {"disable": False},
                }
                for agent in expanded_agents
            ],
        },
    )
    _write_json(
        job_dir / "result.json",
        {
            "id": job_id,
            "finished_at": "2026-08-13T01:00:00Z",
            "n_total_trials": expected_trials,
            "stats": {
                "n_completed_trials": expected_trials,
                "n_errored_trials": 0,
                "n_running_trials": 0,
                "n_pending_trials": 0,
                "n_cancelled_trials": 0,
            },
        },
    )
    for index, agent in enumerate(expanded_agents):
        trial_dir = job_dir / f"trial-{index}"
        trial_config = {
            "task": {"path": task_path},
            "trial_name": trial_dir.name,
            "trials_dir": f"{config['jobs_dir']}/{config['job_name']}",
            "agent": agent,
            "environment": config["environment"],
            "verifier": {"disable": False},
            "job_id": job_id,
        }
        _write_json(trial_dir / "config.json", trial_config)
        _write_json(
            trial_dir / "result.json",
            {
                "task_name": f"application/persona-backtest-{Path(task_path).name}",
                "trial_name": trial_dir.name,
                "task_id": {"path": task_path},
                "task_checksum": task_checksum,
                "config": trial_config,
                "agent_info": {
                    "name": agent["name"],
                    "version": "0.145.0",
                    "model_info": {
                        "name": "gpt-5.6-sol",
                        "provider": "openai",
                    },
                },
                "verifier_result": {"rewards": {"reward": 1.0}},
                "finished_at": "2026-08-13T01:00:00Z",
                "exception_info": None,
            },
        )
        _write_json(
            trial_dir / "artifacts/app/output/survey_result.json",
            {
                "answers": [{"questionId": "decision", "value": "adopt"}],
                "trajectory": [
                    {
                        "actor": "user",
                        "action": "answer_question",
                        "outcome": {"questionId": "decision", "value": "adopt"},
                    }
                ],
            },
        )
        _write_json(
            trial_dir / "verifier/structured_output.json",
            {
                "schemaVersion": "1.0",
                "artifactType": "matraix.trial_evaluation",
                "taskType": "survey",
                "presenceCheck": {
                    "passed": True,
                    "requiredArtifacts": ["survey_result.json"],
                    "missingArtifacts": [],
                },
                "sourceArtifacts": {"surveyResult": "/app/output/survey_result.json"},
                "contexts": [{"key": "question.decision"}],
                "fields": [{"key": "question.decision.response", "value": "adopt"}],
            },
        )
        reward = trial_dir / "verifier/reward.txt"
        reward.parent.mkdir(parents=True, exist_ok=True)
        reward.write_text("1\n", encoding="utf-8")
        persona_path = agent["kwargs"].get("persona_path")
        if persona_path is not None:
            _write_json(
                trial_dir / "persona_meta.json",
                {
                    "persona_path": str((repo_root / persona_path).resolve()),
                    "agent": "persona-codex",
                },
            )


def _successful_runner(
    repo: Path,
    calls: list[tuple[list[str], Path, dict[str, str], bool]],
    state_snapshots: list[dict[str, object]] | None = None,
) -> Callable[..., subprocess.CompletedProcess[str]]:
    def fake_run(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[str]:
        calls.append((list(command), Path(cwd), dict(env), check))
        if state_snapshots is not None:
            state_snapshots.append(
                json.loads(
                    (repo / "persona-backtest-runs/fixture/run-state.json").read_text(
                        encoding="utf-8"
                    )
                )
            )
        _, job_dir = _job_from_command(repo, command)
        _write_complete_job(job_dir)
        return subprocess.CompletedProcess(command, 0)

    return fake_run


def test_runner_forces_oauth_isolates_labels_and_persists_atomic_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catch a bypassed Harbor command, inherited answers, or late state writes."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(repo)
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("SEALED_LABELS_PATH", "/sealed/labels.json")
    monkeypatch.setenv("LABEL_VALUE", "987654321")
    monkeypatch.setenv("GROUND_TRUTH", "adopt")
    monkeypatch.setenv("OUTCOME_PATH", "/sealed/outcomes.json")
    monkeypatch.setenv("ACTUAL_RESPONSE", "adopt")
    monkeypatch.setenv("ANSWER_KEY", "adopt")
    calls: list[tuple[list[str], Path, dict[str, str], bool]] = []
    snapshots: list[dict[str, object]] = []

    status = run_jobs(
        run_dir,
        repo_root=repo,
        command_runner=_successful_runner(repo, calls, snapshots),
    )

    assert status == 0
    assert len(calls) == 2
    assert [command for command, _, _, _ in calls] == [
        [
            "uv",
            "run",
            "--no-sync",
            "harbor",
            "run",
            "-c",
            f"persona-backtest-runs/fixture/configs/case-{index}.none.yaml",
            "--yes",
        ]
        for index in range(2)
    ]
    for command, cwd, env, check in calls:
        assert cwd == repo.resolve()
        assert check is False
        assert env["CODEX_FORCE_AUTH_JSON"] == "1"
        assert env["CODEX_AUTH_JSON_PATH"] == str((home / ".codex/auth.json").resolve())
        assert "OPENAI_API_KEY" not in env
        assert not any(
            marker in key.upper()
            for key in env
            for marker in ("LABEL", "GROUND_TRUTH", "OUTCOME", "ACTUAL", "ANSWER")
        )
        assert "label" not in " ".join(command).lower()

    assert [snapshot["status"] for snapshot in snapshots] == ["running", "running"]
    assert all(
        snapshot["jobs"][-1]["status"] == "running"  # type: ignore[index]
        for snapshot in snapshots
    )
    state = json.loads((run_dir / "run-state.json").read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["finished_at"]
    assert [job["status"] for job in state["jobs"]] == ["completed", "completed"]
    assert [job["return_code"] for job in state["jobs"]] == [0, 0]
    assert all(job["started_at"] and job["finished_at"] for job in state["jobs"])
    assert state["prediction_commitment_sha256"]
    assert (run_dir / "prediction-commitment.json").is_file()
    assert validate_run_provenance(run_dir, repo_root=repo).ok is True
    assert not (run_dir / "run-state.json.tmp").exists()


def test_runner_resolves_generated_paths_from_repo_root_at_any_run_depth(
    tmp_path: Path,
) -> None:
    """Catch config validation that guesses repo_root from config depth."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(
        repo,
        job_count=1,
        run_relative=Path("persona-backtest-runs/team/experiment/fixture"),
    )
    calls: list[tuple[list[str], Path, dict[str, str], bool]] = []

    assert (
        run_jobs(
            run_dir,
            repo_root=repo,
            command_runner=_successful_runner(repo, calls),
        )
        == 0
    )
    assert len(calls) == 1


@pytest.mark.parametrize("defect", ["pins", "hash", "config_model", "task"])
def test_runner_rejects_drift_before_launch(tmp_path: Path, defect: str) -> None:
    """Catch validation that starts earlier jobs before discovering drift."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(repo)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    second = manifest["jobs"][1]
    if defect == "pins":
        manifest["pins"]["reasoning_effort"] = "high"
    elif defect == "hash":
        second["config_sha256"] = "0" * 64
    elif defect == "task":
        task_path = repo / second["task_path"] / "instruction.md"
        task_path.write_text("mutated after prepare\n", encoding="utf-8")
    else:
        config_path = repo / second["config_path"]
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["agents"][0]["model_name"] = "openai/gpt-5.6"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        second["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _write_json(manifest_path, manifest)
    calls: list[object] = []

    with pytest.raises(ValueError, match="pin|sha256|model|task"):
        run_jobs(
            run_dir,
            repo_root=repo,
            command_runner=lambda *args, **kwargs: calls.append((args, kwargs)),
        )

    assert calls == []
    assert not (run_dir / "run-state.json").exists()


def test_runner_stops_at_first_nonzero_return_code(tmp_path: Path) -> None:
    """Catch continuing into later jobs after Harbor reports a failure."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(repo, job_count=3)
    calls: list[list[str]] = []

    def fail_second(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[str]:
        del env, check
        calls.append(list(command))
        if len(calls) == 1:
            _, job_dir = _job_from_command(Path(cwd), command)
            _write_complete_job(job_dir)
            return subprocess.CompletedProcess(command, 0)
        return subprocess.CompletedProcess(command, 23)

    assert run_jobs(run_dir, repo_root=repo, command_runner=fail_second) == 23
    assert len(calls) == 2
    state = json.loads((run_dir / "run-state.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert state["jobs"][-1]["status"] == "failed"
    assert state["jobs"][-1]["return_code"] == 23


@pytest.mark.parametrize(
    "defect",
    [
        "job_unfinished",
        "job_error",
        "wrong_completed_count",
        "trial_exception",
        "missing_survey",
    ],
)
def test_resume_reruns_and_archives_every_incomplete_output(
    tmp_path: Path, defect: str
) -> None:
    """Catch resume treating a shallow result.json presence as completion."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(repo, job_count=1)
    job_dir = run_dir / "jobs/fixture__case-0__none"
    _write_complete_job(job_dir)
    marker = job_dir / "prior-output.txt"
    marker.write_text(defect, encoding="utf-8")

    job_result = json.loads((job_dir / "result.json").read_text(encoding="utf-8"))
    trial_result_path = job_dir / "trial-0/result.json"
    if defect == "job_unfinished":
        job_result["finished_at"] = None
    elif defect == "job_error":
        job_result["stats"]["n_errored_trials"] = 1
    elif defect == "wrong_completed_count":
        job_result["stats"]["n_completed_trials"] = 1
    elif defect == "trial_exception":
        trial = json.loads(trial_result_path.read_text(encoding="utf-8"))
        trial["exception_info"] = {"exception_type": "RuntimeError"}
        _write_json(trial_result_path, trial)
    else:
        (job_dir / "trial-0/artifacts/app/output/survey_result.json").unlink()
    _write_json(job_dir / "result.json", job_result)
    calls: list[tuple[list[str], Path, dict[str, str], bool]] = []

    assert (
        run_jobs(
            run_dir,
            resume=True,
            repo_root=repo,
            command_runner=_successful_runner(repo, calls),
        )
        == 0
    )

    assert len(calls) == 1
    archives = list((run_dir / "jobs").glob(f"{job_dir.name}.previous-*"))
    assert len(archives) == 1
    assert (archives[0] / marker.name).read_text(encoding="utf-8") == defect
    assert (job_dir / "result.json").is_file()


def test_resume_skips_only_a_verifiably_complete_output(tmp_path: Path) -> None:
    """Catch resume rerunning a complete costly job or skipping later work."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(repo)
    complete_job = run_dir / "jobs/fixture__case-0__none"
    _write_complete_job(complete_job)
    calls: list[tuple[list[str], Path, dict[str, str], bool]] = []

    assert (
        run_jobs(
            run_dir,
            resume=True,
            repo_root=repo,
            command_runner=_successful_runner(repo, calls),
        )
        == 0
    )

    assert len(calls) == 1
    assert calls[0][0][-2].endswith("case-1.none.yaml")
    assert complete_job.is_dir()
    state = json.loads((run_dir / "run-state.json").read_text(encoding="utf-8"))
    assert [job["status"] for job in state["jobs"]] == ["skipped", "completed"]


def test_zero_return_without_complete_artifacts_is_a_failure(tmp_path: Path) -> None:
    """Catch reporting green from a process code without consumer artifacts."""
    repo = tmp_path / "lab"
    run_dir = _materialize_run(repo, job_count=1)

    def no_output(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[str]:
        del cwd, env, check
        return subprocess.CompletedProcess(command, 0)

    assert run_jobs(run_dir, repo_root=repo, command_runner=no_output) == 1
    state = json.loads((run_dir / "run-state.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert state["jobs"] == [
        {
            "case_id": "case-0",
            "arm": "none",
            "job_name": "fixture__case-0__none",
            "status": "failed",
            "started_at": state["jobs"][0]["started_at"],
            "finished_at": state["jobs"][0]["finished_at"],
            "return_code": 1,
            "error": "Harbor returned zero but the expected output is incomplete",
        }
    ]
