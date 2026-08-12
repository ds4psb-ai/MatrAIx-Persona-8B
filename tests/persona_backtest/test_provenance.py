from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from tools.persona_backtest.provenance import (
    seal_job_provenance,
    validate_job_provenance,
    validate_run_provenance,
    write_prediction_commitment,
)


PINS = {
    "schema_version": "1.0",
    "upstream_base_sha": "3202a0bf6134776735c4ab4d50de79be8c6a5e8b",
    "persona_1m_repo": "MatrAIx2026/MatrAIx_Persona_1M",
    "persona_1m_revision": "74f1edf9c9d024e6d3e412c3fda0efccfb2029c7",
    "persona_1m_expected_rows": 999847,
    "persona_1m_expected_data_bytes": 4167729762,
    "persona_1m_expected_index_bytes": 2636185600,
    "python": "3.12",
    "codex_cli": "0.145.0",
    "model": "openai/gpt-5.6-sol",
    "reasoning_effort": "ultra",
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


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


def _agent(persona_path: str | None) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "version": "0.145.0",
        "reasoning_effort": "ultra",
    }
    if persona_path is not None:
        kwargs["persona_path"] = persona_path
    return {
        "name": "persona-codex" if persona_path is not None else "codex",
        "model_name": "openai/gpt-5.6-sol",
        "kwargs": kwargs,
    }


def _materialize_job(
    root: Path,
    run_dir: Path,
    *,
    case_id: str,
    arm: str,
    answer: str,
    persona_path: str | None,
) -> dict[str, object]:
    relative_run = run_dir.relative_to(root)
    jobs_dir = relative_run / "jobs"
    task_path = relative_run / "tasks" / case_id
    task_dir = root / task_path
    (task_dir / "input").mkdir(parents=True, exist_ok=True)
    (task_dir / "input/context.md").write_text(
        f"sealed context for {case_id}\n", encoding="utf-8"
    )
    (task_dir / "input/questionnaire.yaml").write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "id": "decision",
                        "type": "single_choice",
                        "options": [
                            {"id": "adopt", "label": "Adopt"},
                            {"id": "decline", "label": "Decline"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Choose one.\n", encoding="utf-8")

    job_name = f"fixture__{case_id}__{arm}"
    agent = _agent(persona_path)
    config_path = relative_run / "configs" / f"{case_id}.{arm}.yaml"
    config = {
        "job_name": job_name,
        "jobs_dir": jobs_dir.as_posix(),
        "n_attempts": 1,
        "environment": {"type": "docker", "delete": False},
        "agents": [agent],
        "tasks": [{"path": task_path.as_posix()}],
    }
    absolute_config = root / config_path
    absolute_config.parent.mkdir(parents=True, exist_ok=True)
    absolute_config.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    job_dir = root / jobs_dir / job_name
    job_id = f"job-{case_id}-{arm}"
    trial_name = f"trial-{case_id}-{arm}"
    trial_dir = job_dir / trial_name
    task_checksum = hashlib.sha256(case_id.encode()).hexdigest()
    trial_config = {
        "task": {"path": task_path.as_posix()},
        "trial_name": trial_name,
        "trials_dir": f"{jobs_dir.as_posix()}/{job_name}",
        "agent": agent,
        "environment": {"type": "docker", "delete": False},
        "verifier": {"disable": False},
        "job_id": job_id,
    }
    _write_json(job_dir / "config.json", config)
    _write_json(
        job_dir / "lock.json",
        {
            "schema_version": 1,
            "trials": [
                {
                    "task": {
                        "path": task_path.as_posix(),
                        "digest": f"sha256:{task_checksum}",
                    },
                    "agent": agent,
                    "environment": {"type": "docker", "delete": False},
                    "verifier": {"disable": False},
                }
            ],
        },
    )
    _write_json(
        job_dir / "result.json",
        {
            "id": job_id,
            "finished_at": "2026-08-13T01:00:00Z",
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
    _write_json(trial_dir / "config.json", trial_config)
    _write_json(
        trial_dir / "result.json",
        {
            "task_name": f"application/persona-backtest-{case_id}",
            "trial_name": trial_name,
            "task_id": {"path": task_path.as_posix()},
            "task_checksum": task_checksum,
            "config": trial_config,
            "agent_info": {
                "name": agent["name"],
                "version": "0.145.0",
                "model_info": {"name": "gpt-5.6-sol", "provider": "openai"},
            },
            "verifier_result": {"rewards": {"reward": 1.0}},
            "exception_info": None,
            "finished_at": "2026-08-13T01:00:00Z",
        },
    )
    _write_json(
        trial_dir / "artifacts/app/output/survey_result.json",
        {
            "answers": [{"questionId": "decision", "value": answer}],
            "trajectory": [
                {
                    "actor": "user",
                    "action": "answer_question",
                    "outcome": {"questionId": "decision", "value": answer},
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
            "fields": [
                {
                    "key": "question.decision.response",
                    "role": "primary",
                    "value": answer,
                }
            ],
        },
    )
    (trial_dir / "verifier/reward.txt").write_text("1\n", encoding="utf-8")
    if persona_path is not None:
        _write_json(
            trial_dir / "persona_meta.json",
            {
                "persona_path": str((root / persona_path).resolve()),
                "agent": "persona-codex",
            },
        )

    return {
        "case_id": case_id,
        "arm": arm,
        "donor_case_id": case_id if arm == "matched" else None,
        "job_name": job_name,
        "jobs_dir": jobs_dir.as_posix(),
        "task_path": task_path.as_posix(),
        "task_sha256": _task_digest(task_dir),
        "config_path": config_path.as_posix(),
        "config_sha256": hashlib.sha256(absolute_config.read_bytes()).hexdigest(),
        "expected_trials": 1,
        "persona_paths": [persona_path] if persona_path is not None else [],
        "persona_sha256": (
            [hashlib.sha256((root / persona_path).read_bytes()).hexdigest()]
            if persona_path is not None
            else []
        ),
    }


def _materialize_run(root: Path) -> Path:
    run_dir = root / "runs/fixture"
    gates = root / "configs/persona-backtest/gates.yaml"
    gates.parent.mkdir(parents=True, exist_ok=True)
    gates.write_bytes(
        (
            Path(__file__).resolve().parents[2] / "configs/persona-backtest/gates.yaml"
        ).read_bytes()
    )
    persona = root / "personas/alex.yaml"
    persona.parent.mkdir(parents=True, exist_ok=True)
    persona.write_text("schema_version: v2\npersona_id: alex\n", encoding="utf-8")
    jobs = [
        _materialize_job(
            root,
            run_dir,
            case_id="case-0",
            arm="matched",
            answer="adopt",
            persona_path="personas/alex.yaml",
        ),
        _materialize_job(
            root,
            run_dir,
            case_id="case-0",
            arm="none",
            answer="decline",
            persona_path=None,
        ),
    ]
    _write_json(
        run_dir / "manifest.json",
        {
            "schema_version": "1.0",
            "experiment_id": "fixture",
            "pins": PINS,
            "seed": 20260813,
            "concurrency": 1,
            "gates_sha256": hashlib.sha256(gates.read_bytes()).hexdigest(),
            "label_sha256": "a" * 64,
            "jobs": jobs,
        },
    )
    return run_dir


def _complete_state(run_dir: Path, commitment_sha256: str) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    _write_json(
        run_dir / "run-state.json",
        {
            "schema_version": "1.0",
            "experiment_id": "fixture",
            "resume": False,
            "status": "completed",
            "started_at": "2026-08-13T00:00:00Z",
            "updated_at": "2026-08-13T01:00:00Z",
            "finished_at": "2026-08-13T01:00:00Z",
            "prediction_commitment_sha256": commitment_sha256,
            "jobs": [
                {
                    "case_id": job["case_id"],
                    "arm": job["arm"],
                    "job_name": job["job_name"],
                    "status": "completed",
                    "started_at": "2026-08-13T00:00:00Z",
                    "finished_at": "2026-08-13T01:00:00Z",
                    "return_code": 0,
                    "receipt_sha256": json.loads(
                        (run_dir / "receipts" / f"{job['job_name']}.json").read_text(
                            encoding="utf-8"
                        )
                    )["root_sha256"],
                }
                for job in manifest["jobs"]
            ],
        },
    )


def _finalize(root: Path, run_dir: Path) -> str:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for job in manifest["jobs"]:
        seal_job_provenance(run_dir, str(job["job_name"]), repo_root=root)
    commitment = write_prediction_commitment(run_dir, repo_root=root)
    digest = commitment["root_sha256"]
    assert isinstance(digest, str)
    _complete_state(run_dir, digest)
    return digest


def test_commitment_is_deterministic_and_validates_full_execution(
    tmp_path: Path,
) -> None:
    """Catch commitment nondeterminism or metadata-only completion checks."""
    run_dir = _materialize_run(tmp_path)

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for job in manifest["jobs"]:
        seal_job_provenance(run_dir, str(job["job_name"]), repo_root=tmp_path)
    first = write_prediction_commitment(run_dir, repo_root=tmp_path)
    second = write_prediction_commitment(run_dir, repo_root=tmp_path)
    assert first == second
    _complete_state(run_dir, str(first["root_sha256"]))

    report = validate_run_provenance(run_dir, repo_root=tmp_path)
    assert report.ok is True
    assert report.errors == ()
    assert report.required_jobs == 2
    assert report.verified_jobs == 2
    assert report.required_trials == 2
    assert report.verified_trials == 2
    assert report.commitment_sha256 == first["root_sha256"]
    persisted = json.loads(
        (run_dir / "prediction-commitment.json").read_text(encoding="utf-8")
    )
    assert persisted == first
    assert set(persisted) == {
        "schema_version",
        "algorithm",
        "experiment_id",
        "manifest_sha256",
        "task_tree_sha256",
        "jobs",
        "files",
        "root_sha256",
    }
    assert {
        job["job_name"]: (
            job["receipt_path"],
            job["receipt_sha256"],
        )
        for job in persisted["jobs"]
    } == {
        job["job_name"]: (
            f"runs/fixture/receipts/{job['job_name']}.json",
            json.loads(
                (run_dir / "receipts" / f"{job['job_name']}.json").read_text(
                    encoding="utf-8"
                )
            )["root_sha256"],
        )
        for job in manifest["jobs"]
    }


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        ("agent", "agent_info"),
        ("reasoning", "reasoning"),
        ("persona", "persona"),
        ("result_reward", "reward"),
        ("reward_file", "reward"),
        ("structured", "structured"),
        ("trajectory", "trajectory"),
        ("missing_trial", "trial"),
    ],
)
def test_validation_rejects_invalid_provenance_even_with_success_summaries(
    tmp_path: Path, mutation: str, expected_error: str
) -> None:
    """Catch trusting Harbor's aggregate completed count over trial evidence."""
    run_dir = _materialize_run(tmp_path)
    _finalize(tmp_path, run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    matched = manifest["jobs"][0]
    job_dir = tmp_path / matched["jobs_dir"] / matched["job_name"]
    trial_dir = next(path for path in job_dir.iterdir() if path.is_dir())

    if mutation == "agent":
        result_path = trial_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["agent_info"]["version"] = "0.144.0"
        _write_json(result_path, result)
    elif mutation == "reasoning":
        config_path = trial_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["agent"]["kwargs"]["reasoning_effort"] = "high"
        _write_json(config_path, config)
    elif mutation == "persona":
        meta_path = trial_dir / "persona_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["persona_path"] = str((tmp_path / "personas/other.yaml").resolve())
        _write_json(meta_path, meta)
    elif mutation == "result_reward":
        result_path = trial_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["verifier_result"]["rewards"]["reward"] = 0.0
        _write_json(result_path, result)
    elif mutation == "reward_file":
        (trial_dir / "verifier/reward.txt").write_text("0\n", encoding="utf-8")
    elif mutation == "structured":
        structured_path = trial_dir / "verifier/structured_output.json"
        structured = json.loads(structured_path.read_text(encoding="utf-8"))
        structured["presenceCheck"]["passed"] = False
        _write_json(structured_path, structured)
    elif mutation == "trajectory":
        survey_path = trial_dir / "artifacts/app/output/survey_result.json"
        survey = json.loads(survey_path.read_text(encoding="utf-8"))
        survey["trajectory"] = []
        _write_json(survey_path, survey)
    else:
        for path in sorted(trial_dir.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        trial_dir.rmdir()

    report = validate_run_provenance(run_dir, repo_root=tmp_path)
    assert report.ok is False
    assert any(expected_error in error for error in report.errors)


def test_commitment_detects_task_edits_and_arm_result_swaps(tmp_path: Path) -> None:
    """Catch a path-insensitive digest that lets result files move between arms."""
    run_dir = _materialize_run(tmp_path)
    _finalize(tmp_path, run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    task_file = tmp_path / manifest["jobs"][0]["task_path"] / "instruction.md"
    original = task_file.read_bytes()
    task_file.write_bytes(original + b"changed\n")
    report = validate_run_provenance(run_dir, repo_root=tmp_path)
    assert report.ok is False
    assert any("commitment" in error or "task tree" in error for error in report.errors)

    task_file.write_bytes(original)
    first, second = manifest["jobs"]
    first_trial = next(
        path
        for path in (tmp_path / first["jobs_dir"] / first["job_name"]).iterdir()
        if path.is_dir()
    )
    second_trial = next(
        path
        for path in (tmp_path / second["jobs_dir"] / second["job_name"]).iterdir()
        if path.is_dir()
    )
    first_survey = first_trial / "artifacts/app/output/survey_result.json"
    second_survey = second_trial / "artifacts/app/output/survey_result.json"
    first_bytes = first_survey.read_bytes()
    first_survey.write_bytes(second_survey.read_bytes())
    second_survey.write_bytes(first_bytes)

    report = validate_run_provenance(run_dir, repo_root=tmp_path)
    assert report.ok is False
    assert any(
        "commitment" in error
        or "job receipt" in error
        or "decision evidence mismatch" in error
        for error in report.errors
    )


def test_run_state_must_cover_every_manifest_job(tmp_path: Path) -> None:
    """Catch scoring a partial run with a stale completed status."""
    run_dir = _materialize_run(tmp_path)
    _finalize(tmp_path, run_dir)
    state_path = run_dir / "run-state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["jobs"].pop()
    _write_json(state_path, state)

    report = validate_run_provenance(run_dir, repo_root=tmp_path)
    assert report.ok is False
    assert any("run-state" in error for error in report.errors)


def test_single_job_validation_does_not_require_labels_or_run_state(
    tmp_path: Path,
) -> None:
    """Catch coupling the runner's per-job check to sealed labels or final state."""
    run_dir = _materialize_run(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    report = validate_job_provenance(
        run_dir,
        str(manifest["jobs"][0]["job_name"]),
        repo_root=tmp_path,
    )

    assert report.ok is True
    assert report.required_jobs == 1
    assert report.verified_jobs == 1
    assert report.required_trials == 1
    assert report.verified_trials == 1
    assert not (run_dir / "run-state.json").exists()


@pytest.mark.parametrize(
    "surface", ["trajectory", "structured_field", "structured_facet"]
)
def test_decision_must_match_trajectory_and_structured_output(
    tmp_path: Path, surface: str
) -> None:
    """Catch a valid-looking survey result unsupported by its verifier evidence."""
    run_dir = _materialize_run(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    job = manifest["jobs"][0]
    job_dir = tmp_path / job["jobs_dir"] / job["job_name"]
    trial_dir = next(path for path in job_dir.iterdir() if path.is_dir())

    if surface == "trajectory":
        survey_path = trial_dir / "artifacts/app/output/survey_result.json"
        survey = json.loads(survey_path.read_text(encoding="utf-8"))
        survey["trajectory"][0]["outcome"]["value"] = "decline"
        _write_json(survey_path, survey)
    else:
        structured_path = trial_dir / "verifier/structured_output.json"
        structured = json.loads(structured_path.read_text(encoding="utf-8"))
        if surface == "structured_field":
            structured["fields"][0]["value"] = "decline"
        else:
            structured["fields"] = []
            structured["contexts"] = [
                {
                    "key": "question.decision",
                    "contextType": "question_response",
                    "facets": [
                        {
                            "key": "response",
                            "role": "primary",
                            "value": "decline",
                        }
                    ],
                }
            ]
        _write_json(structured_path, structured)

    report = validate_job_provenance(run_dir, str(job["job_name"]), repo_root=tmp_path)
    assert report.ok is False
    assert any("decision evidence mismatch" in error for error in report.errors)


def test_precommit_survey_swap_is_rejected_by_semantic_evidence(tmp_path: Path) -> None:
    """Catch a finalizer blessing arm-swapped surveys before any commitment exists."""
    run_dir = _materialize_run(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    first, second = manifest["jobs"]
    first_trial = next(
        path
        for path in (tmp_path / first["jobs_dir"] / first["job_name"]).iterdir()
        if path.is_dir()
    )
    second_trial = next(
        path
        for path in (tmp_path / second["jobs_dir"] / second["job_name"]).iterdir()
        if path.is_dir()
    )
    first_survey = first_trial / "artifacts/app/output/survey_result.json"
    second_survey = second_trial / "artifacts/app/output/survey_result.json"
    first_bytes = first_survey.read_bytes()
    first_survey.write_bytes(second_survey.read_bytes())
    second_survey.write_bytes(first_bytes)

    with pytest.raises(ValueError, match="decision evidence mismatch"):
        write_prediction_commitment(run_dir, repo_root=tmp_path)


def test_job_receipt_seals_artifacts_before_later_jobs_finish(tmp_path: Path) -> None:
    """Catch terminal commitment blessing edits made after an earlier job completed."""
    run_dir = _materialize_run(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    first, second = manifest["jobs"]

    first_receipt = seal_job_provenance(
        run_dir, str(first["job_name"]), repo_root=tmp_path
    )
    assert first_receipt["root_sha256"]
    receipt_path = run_dir / "receipts" / f"{first['job_name']}.json"
    before = receipt_path.read_bytes()

    first_job = tmp_path / first["jobs_dir"] / first["job_name"]
    first_trial = next(path for path in first_job.iterdir() if path.is_dir())
    survey_path = first_trial / "artifacts/app/output/survey_result.json"
    survey = json.loads(survey_path.read_text(encoding="utf-8"))
    survey["answers"][0]["value"] = "decline"
    survey["trajectory"][0]["outcome"]["value"] = "decline"
    structured_path = first_trial / "verifier/structured_output.json"
    structured = json.loads(structured_path.read_text(encoding="utf-8"))
    structured["fields"][0]["value"] = "decline"
    _write_json(survey_path, survey)
    _write_json(structured_path, structured)

    seal_job_provenance(run_dir, str(second["job_name"]), repo_root=tmp_path)
    with pytest.raises(ValueError, match="job receipt.*current artifacts"):
        write_prediction_commitment(run_dir, repo_root=tmp_path)
    assert receipt_path.read_bytes() == before


def test_existing_job_receipt_is_validated_not_rewritten(tmp_path: Path) -> None:
    """Catch resume silently replacing the evidence boundary it must verify."""
    run_dir = _materialize_run(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    job = manifest["jobs"][0]
    seal_job_provenance(run_dir, str(job["job_name"]), repo_root=tmp_path)
    receipt_path = run_dir / "receipts" / f"{job['job_name']}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["root_sha256"] = "0" * 64
    _write_json(receipt_path, receipt)
    before = receipt_path.read_bytes()

    with pytest.raises(ValueError, match="job receipt"):
        seal_job_provenance(run_dir, str(job["job_name"]), repo_root=tmp_path)
    assert receipt_path.read_bytes() == before


def test_persona_content_drift_cannot_be_sealed_or_finalized(tmp_path: Path) -> None:
    """Catch receipts blessing persona contents changed after prepare."""
    run_dir = _materialize_run(tmp_path)
    persona = tmp_path / "personas/alex.yaml"
    persona.write_text("schema_version: v2\npersona_id: mallory\n", encoding="utf-8")

    report = validate_job_provenance(
        run_dir,
        "fixture__case-0__matched",
        repo_root=tmp_path,
    )
    assert report.ok is False
    assert any("persona sha256 mismatch" in error for error in report.errors)
    with pytest.raises(ValueError, match="persona sha256 mismatch"):
        seal_job_provenance(
            run_dir,
            "fixture__case-0__matched",
            repo_root=tmp_path,
        )
    with pytest.raises(ValueError, match="persona sha256 mismatch"):
        write_prediction_commitment(run_dir, repo_root=tmp_path)


def test_gate_policy_drift_fails_provenance_before_scoring(tmp_path: Path) -> None:
    """Catch finalization blessing thresholds changed after prepare."""
    run_dir = _materialize_run(tmp_path)
    gates = tmp_path / "configs/persona-backtest/gates.yaml"
    gates.write_bytes(gates.read_bytes() + b"\n# changed after prepare\n")

    report = validate_job_provenance(
        run_dir,
        "fixture__case-0__matched",
        repo_root=tmp_path,
    )
    assert report.ok is False
    assert any("gates sha256 mismatch" in error for error in report.errors)
    with pytest.raises(ValueError, match="gates sha256 mismatch"):
        seal_job_provenance(
            run_dir,
            "fixture__case-0__matched",
            repo_root=tmp_path,
        )
