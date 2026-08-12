from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from tools.persona_backtest import scoring as scoring_module
from tools.persona_backtest.provenance import (
    ProvenanceReport,
    seal_job_provenance,
    task_tree_sha256,
    validate_run_provenance as real_validate_run_provenance,
    write_prediction_commitment,
)
from tools.persona_backtest.scoring import parse_decision, score_run


ARMS = ("matched", "shuffled", "none")
OPTIONS = ("adopt", "decline")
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


@pytest.fixture(autouse=True)
def _stub_execution_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep statistical unit fixtures small; one test restores the real validator."""

    def trusted(run_dir: Path, *, repo_root: Path | None = None) -> ProvenanceReport:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        jobs = manifest.get("jobs", [])
        trials = sum(job.get("expected_trials", 0) for job in jobs)
        return ProvenanceReport(
            ok=True,
            errors=(),
            required_jobs=len(jobs),
            verified_jobs=len(jobs),
            required_trials=trials,
            verified_trials=trials,
            commitment_sha256="f" * 64,
        )

    monkeypatch.setattr(scoring_module, "validate_run_provenance", trusted)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_trial(
    trial_dir: Path,
    answers: object,
    *,
    task_path: str | None = None,
    agent: dict[str, object] | None = None,
    job_id: str | None = None,
    task_checksum: str | None = None,
) -> None:
    config_path = trial_dir / "config.json"
    result_path = trial_dir / "result.json"
    if agent is not None:
        assert task_path is not None
        assert job_id is not None
        assert task_checksum is not None
        config: dict[str, object] = {
            "task": {"path": task_path},
            "trial_name": trial_dir.name,
            "trials_dir": str(trial_dir.parent),
            "agent": agent,
            "environment": {"type": "docker", "delete": False},
            "verifier": {"disable": False},
            "job_id": job_id,
        }
        _write_json(config_path, config)
        _write_json(
            result_path,
            {
                "task_name": f"application/{trial_dir.parent.name}",
                "trial_name": trial_dir.name,
                "task_id": {"path": task_path},
                "task_checksum": task_checksum,
                "config": config,
                "agent_info": {
                    "name": agent["name"],
                    "version": PINS["codex_cli"],
                    "model_info": {"name": "gpt-5.6-sol", "provider": "openai"},
                },
                "verifier_result": {"rewards": {"reward": 1.0}},
                "finished_at": "2026-08-13T00:01:00Z",
                "exception_info": None,
            },
        )
        kwargs = agent["kwargs"]
        assert isinstance(kwargs, dict)
        persona_path = kwargs.get("persona_path")
        if isinstance(persona_path, str):
            _write_json(
                trial_dir / "persona_meta.json",
                {
                    "persona_path": str(
                        (trial_dir.parents[4] / persona_path).resolve()
                    ),
                    "agent": "persona-codex",
                },
            )
    elif not config_path.exists():
        config = {"trial_name": trial_dir.name}
        if task_path is not None:
            config["task"] = {"path": task_path}
        _write_json(config_path, config)
        _write_json(
            result_path,
            {
                "finished_at": "2026-08-13T00:01:00Z",
                "exception_info": None,
            },
        )

    trajectory_value = None
    if isinstance(answers, list):
        decision_values = [
            answer.get("value")
            for answer in answers
            if isinstance(answer, dict) and answer.get("questionId") == "decision"
        ]
        if len(decision_values) == 1:
            trajectory_value = decision_values[0]
    _write_json(
        trial_dir / "artifacts/app/output/survey_result.json",
        {
            "schemaVersion": "1.0",
            "answers": answers,
            "trajectory": [
                {
                    "actor": "user",
                    "action": "answer_question",
                    "outcome": {
                        "questionId": "decision",
                        "value": trajectory_value,
                    },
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
                    "value": trajectory_value,
                }
            ],
        },
    )
    (trial_dir / "verifier/reward.txt").parent.mkdir(parents=True, exist_ok=True)
    (trial_dir / "verifier/reward.txt").write_text("1\n", encoding="utf-8")


def _agent(persona_path: str | None) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "version": PINS["codex_cli"],
        "reasoning_effort": PINS["reasoning_effort"],
    }
    if persona_path is not None:
        kwargs["persona_path"] = persona_path
    return {
        "name": "persona-codex" if persona_path is not None else "codex",
        "model_name": PINS["model"],
        "kwargs": kwargs,
    }


def _finalize_fixture(root: Path, run_dir: Path) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    receipts = {
        job["job_name"]: seal_job_provenance(run_dir, job["job_name"], repo_root=root)
        for job in manifest["jobs"]
    }
    commitment = write_prediction_commitment(run_dir, repo_root=root)
    _write_json(
        run_dir / "run-state.json",
        {
            "schema_version": "1.0",
            "experiment_id": manifest["experiment_id"],
            "resume": False,
            "status": "completed",
            "started_at": "2026-08-13T00:00:00Z",
            "updated_at": "2026-08-13T00:01:00Z",
            "finished_at": "2026-08-13T00:01:00Z",
            "prediction_commitment_sha256": commitment["root_sha256"],
            "jobs": [
                {
                    "case_id": job["case_id"],
                    "arm": job["arm"],
                    "job_name": job["job_name"],
                    "status": "completed",
                    "started_at": "2026-08-13T00:00:00Z",
                    "finished_at": "2026-08-13T00:01:00Z",
                    "return_code": 0,
                    "receipt_sha256": receipts[job["job_name"]]["root_sha256"],
                }
                for job in manifest["jobs"]
            ],
        },
    )


def _responses(mode: str, case_index: int, arm: str, trials: int) -> list[str]:
    majority = OPTIONS[case_index % 2]
    minority = OPTIONS[(case_index + 1) % 2]
    if mode == "inconclusive":
        return [majority, minority] * (trials // 2)
    if mode == "matched_worse":
        good_arm = arm != "matched"
    else:
        good_arm = arm == "matched"
    if mode == "collapse":
        return [majority] * trials
    majority_count = round(trials * (0.8 if good_arm else 0.2))
    return [majority] * majority_count + [minority] * (trials - majority_count)


def _materialize_scoring_fixture(
    root: Path,
    *,
    mode: str,
    case_count: int = 8,
    trials: int = 10,
    full_provenance: bool = False,
) -> tuple[Path, Path, Path]:
    run_dir = root / "runs" / mode
    gates_path = root / "configs/persona-backtest/gates.yaml"
    gates_path.parent.mkdir(parents=True, exist_ok=True)
    gates_path.write_bytes(
        (
            Path(__file__).resolve().parents[2] / "configs/persona-backtest/gates.yaml"
        ).read_bytes()
    )
    labels_path = root / "sealed" / f"{mode}.json"
    report_path = run_dir / "report.json"
    labels_cases: list[dict[str, object]] = []
    jobs: list[dict[str, object]] = []

    for case_index in range(case_count):
        case_id = f"case-{case_index:02d}"
        majority = OPTIONS[case_index % 2]
        minority = OPTIONS[(case_index + 1) % 2]
        labels_cases.append(
            {
                "case_id": case_id,
                "counts": {majority: 80, minority: 20},
            }
        )
        task_path = run_dir / "tasks" / case_id
        questionnaire = {
            "schemaVersion": "1.0",
            "id": "persona_backtest_decision",
            "title": "Historical decision simulation",
            "questions": [
                {
                    "id": "decision",
                    "prompt": "Which action would you take?",
                    "type": "single_choice",
                    "required": True,
                    "options": [
                        {"id": "adopt", "label": "Adopt"},
                        {"id": "decline", "label": "Decline"},
                    ],
                }
            ],
        }
        questionnaire_path = task_path / "input" / "questionnaire.yaml"
        questionnaire_path.parent.mkdir(parents=True, exist_ok=True)
        questionnaire_path.write_text(yaml.safe_dump(questionnaire), encoding="utf-8")
        (task_path / "input/context.md").write_text(
            f"sealed context for {case_id}\n", encoding="utf-8"
        )
        (task_path / "instruction.md").write_text("Choose one.\n", encoding="utf-8")
        task_digest = task_tree_sha256(task_path)

        for arm in ARMS:
            job_name = f"backtest-{case_id}-{arm}"
            jobs_dir = run_dir / "jobs"
            job_dir = jobs_dir / job_name
            relative_jobs_dir = jobs_dir.relative_to(root).as_posix()
            relative_task_path = task_path.relative_to(root).as_posix()
            persona_paths: list[str] = []
            persona_sha256: list[str] = []
            if full_provenance and arm != "none":
                for trial_index in range(trials):
                    persona_path = (
                        Path("personas")
                        / mode
                        / case_id
                        / arm
                        / f"persona-{trial_index:04d}.yaml"
                    )
                    absolute_persona = root / persona_path
                    absolute_persona.parent.mkdir(parents=True, exist_ok=True)
                    absolute_persona.write_text(
                        f"schema_version: v2\npersona_id: {case_id}-{arm}-{trial_index}\n",
                        encoding="utf-8",
                    )
                    persona_paths.append(persona_path.as_posix())
                    persona_sha256.append(
                        hashlib.sha256(absolute_persona.read_bytes()).hexdigest()
                    )
            agents = (
                [_agent(persona_path) for persona_path in persona_paths]
                if persona_paths
                else [_agent(None)]
            )
            config_path = run_dir / "configs" / f"{case_id}.{arm}.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config = (
                {
                    "job_name": job_name,
                    "jobs_dir": relative_jobs_dir,
                    "n_attempts": trials if arm == "none" else 1,
                    "environment": {"type": "docker", "delete": False},
                    "agents": agents,
                    "tasks": [{"path": relative_task_path}],
                }
                if full_provenance
                else {
                    "job_name": job_name,
                    "jobs_dir": relative_jobs_dir,
                    "tasks": [{"path": relative_task_path}],
                }
            )
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
            )
            choices = _responses(mode, case_index, arm, trials)
            job_id = f"job-{case_id}-{arm}"
            lock_trials: list[dict[str, object]] = []
            for trial_index, choice in enumerate(choices):
                agent = (
                    agents[trial_index]
                    if full_provenance and arm != "none"
                    else agents[0]
                )
                task_checksum = hashlib.sha256(
                    f"{case_id}:{arm}:{trial_index}".encode()
                ).hexdigest()
                _write_trial(
                    job_dir / f"trial-{trial_index:04d}",
                    [{"questionId": "decision", "value": choice}],
                    task_path=relative_task_path,
                    agent=agent if full_provenance else None,
                    job_id=job_id if full_provenance else None,
                    task_checksum=task_checksum if full_provenance else None,
                )
                lock_trials.append(
                    {
                        "task": {
                            "path": relative_task_path,
                            "digest": f"sha256:{task_checksum}",
                        },
                        "agent": agent,
                        "environment": {"type": "docker", "delete": False},
                        "verifier": {"disable": False},
                    }
                )
            _write_json(
                job_dir / "result.json",
                {
                    "id": job_id,
                    "started_at": "2026-08-13T00:00:00Z",
                    "finished_at": "2026-08-13T00:01:00Z",
                    "n_total_trials": trials,
                    "stats": {
                        "n_completed_trials": trials,
                        "n_errored_trials": 0,
                        "n_running_trials": 0,
                        "n_pending_trials": 0,
                        "n_cancelled_trials": 0,
                    },
                },
            )
            _write_json(job_dir / "config.json", config)
            if full_provenance:
                _write_json(
                    job_dir / "lock.json",
                    {"schema_version": 1, "trials": lock_trials},
                )
            jobs.append(
                {
                    "case_id": case_id,
                    "arm": arm,
                    "donor_case_id": (
                        case_id
                        if arm == "matched"
                        else (
                            f"case-{(case_index + 1) % case_count:02d}"
                            if arm == "shuffled"
                            else None
                        )
                    ),
                    "job_name": job_name,
                    "jobs_dir": relative_jobs_dir,
                    "task_path": relative_task_path,
                    "task_sha256": task_digest,
                    "config_path": str(config_path.relative_to(root)),
                    "config_sha256": hashlib.sha256(
                        config_path.read_bytes()
                    ).hexdigest(),
                    "expected_trials": trials,
                    "persona_paths": persona_paths,
                    "persona_sha256": persona_sha256,
                }
            )

    labels = {
        "schema_version": "1.0",
        "experiment_id": f"fixture-{mode}",
        "cases": labels_cases,
    }
    _write_json(labels_path, labels)
    _write_json(
        run_dir / "manifest.json",
        {
            "schema_version": "1.0",
            "experiment_id": f"fixture-{mode}",
            "pins": PINS,
            "seed": 20260813,
            "concurrency": 2,
            "gates_sha256": hashlib.sha256(gates_path.read_bytes()).hexdigest(),
            "label_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
            "jobs": jobs,
        },
    )
    if full_provenance:
        _finalize_fixture(root, run_dir)
    return run_dir, labels_path, report_path


def test_parse_decision_never_coerces_invalid_output(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"

    _write_trial(trial_dir, [])
    parsed = parse_decision(trial_dir, set(OPTIONS))
    assert parsed.option_id is None
    assert parsed.invalid_reason == "missing_decision"

    _write_trial(
        trial_dir,
        [
            {"questionId": "decision", "value": "adopt"},
            {"questionId": "decision", "value": "decline"},
        ],
    )
    parsed = parse_decision(trial_dir, set(OPTIONS))
    assert parsed.option_id is None
    assert parsed.invalid_reason == "duplicate_decision"

    _write_trial(trial_dir, [{"questionId": "decision", "value": "other"}])
    parsed = parse_decision(trial_dir, set(OPTIONS))
    assert parsed.option_id is None
    assert parsed.invalid_reason == "unknown_option"

    _write_trial(trial_dir, [{"questionId": "decision"}])
    parsed = parse_decision(trial_dir, set(OPTIONS))
    assert parsed.option_id is None
    assert parsed.invalid_reason == "malformed_decision"


@pytest.mark.parametrize(
    ("mode", "status", "exit_code"),
    [
        ("matched_wins", "HOLD", 2),
        ("inconclusive", "HOLD", 2),
        ("matched_worse", "FAIL", 3),
    ],
)
def test_score_status_exit_and_usage_contract(
    mode: str, status: str, exit_code: int, tmp_path: Path
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode=mode
    )

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))

    assert report.status == status
    assert report.exit_code == exit_code
    assert persisted["status"] == status
    assert persisted["exit_code"] == exit_code
    assert set(persisted) >= {
        "schema_version",
        "status",
        "exit_code",
        "claim_allowed",
        "reasons",
        "allowed_use",
        "blocked_use",
        "pins",
        "population",
        "arms",
        "cases",
        "comparisons",
        "thresholds",
        "integrity",
    }
    assert persisted["claim_allowed"] is (status == "PASS")
    if status == "PASS":
        assert persisted["allowed_use"] == [
            "style_variation",
            "hypothesis_generation",
            "user_response_prediction",
        ]
        assert persisted["blocked_use"] == []
    else:
        assert persisted["allowed_use"] == [
            "style_variation",
            "hypothesis_generation",
        ]
        assert persisted["blocked_use"] == ["user_response_prediction"]


def test_incomplete_job_is_integrity_fail_and_report_is_still_written(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="incomplete"
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    first_job = manifest["jobs"][0]
    job_result_path = (
        tmp_path / first_job["jobs_dir"] / first_job["job_name"] / "result.json"
    )
    job_result = json.loads(job_result_path.read_text())
    job_result["stats"]["n_completed_trials"] -= 1
    _write_json(job_result_path, job_result)

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text())

    assert report.status == "FAIL"
    assert report.exit_code == 3
    assert persisted["integrity"]["ok"] is False
    assert any("incomplete required job" in reason for reason in report.reasons)
    assert persisted["allowed_use"] == []
    assert persisted["blocked_use"] == [
        "style_variation",
        "hypothesis_generation",
        "user_response_prediction",
    ]


def test_incomplete_trial_fails_even_when_job_summary_claims_complete(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="incomplete-trial", case_count=1, trials=200
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    first_job = manifest["jobs"][0]
    job_dir = tmp_path / first_job["jobs_dir"] / first_job["job_name"]
    trial_dir = sorted(path for path in job_dir.iterdir() if path.is_dir())[0]
    trial_result_path = trial_dir / "result.json"
    trial_result = json.loads(trial_result_path.read_text())
    trial_result["finished_at"] = None
    _write_json(trial_result_path, trial_result)

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)

    assert report.status == "FAIL"
    assert any("incomplete trial" in reason for reason in report.reasons)


def test_changed_label_bytes_fail_before_scoring(tmp_path: Path) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="label-mutation"
    )
    labels_path.write_bytes(labels_path.read_bytes() + b"\n")

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text())

    assert report.status == "FAIL"
    assert persisted["integrity"]["label_sha256_match"] is False
    assert persisted["cases"] == []
    assert persisted["allowed_use"] == []


def test_valid_rate_below_point_nine_five_is_fail_not_imputed(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="invalid-rate"
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for job in (item for item in manifest["jobs"] if item["arm"] == "matched"):
        job_dir = tmp_path / job["jobs_dir"] / job["job_name"]
        _write_trial(
            sorted(path for path in job_dir.iterdir() if path.is_dir())[0],
            [{"questionId": "decision", "value": "not-an-option"}],
            task_path=job["task_path"],
        )

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    matched = json.loads(report_path.read_text())["arms"]["matched"]

    assert report.status == "FAIL"
    assert matched["valid_response_rate"] < 0.95
    assert matched["invalid_reasons"] == {"unknown_option": 8}


def test_identical_answers_have_one_effective_choice_and_cannot_pass(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path,
        mode="collapse",
        case_count=1,
        trials=200,
    )

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text())
    matched_case = persisted["cases"][0]["arms"]["matched"]

    assert report.status == "HOLD"
    assert matched_case["normalized_entropy"] == 0.0
    assert matched_case["effective_choice_count"] == 1.0
    assert "icc" not in matched_case
    assert "effective_sample_size" not in matched_case
    assert persisted["cases"][0]["historical_distribution"] == {
        "adopt": 0.8,
        "decline": 0.2,
    }


def test_balanced_binary_answers_have_two_effective_choices(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="inconclusive", case_count=1, trials=200
    )

    score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    matched_case = json.loads(report_path.read_text())["cases"][0]["arms"]["matched"]

    assert matched_case["normalized_entropy"] == pytest.approx(1.0)
    assert matched_case["effective_choice_count"] == pytest.approx(2.0)


def test_stage_b_matched_wins_can_pass(tmp_path: Path) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="matched_wins", case_count=30
    )

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)

    assert report.status == "PASS"
    assert report.claim_allowed is True


def test_selectively_missing_case_cannot_pass_at_overall_point_nine_five(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="selective-missing", case_count=20
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    job = next(
        item
        for item in manifest["jobs"]
        if item["case_id"] == "case-00" and item["arm"] == "matched"
    )
    job_dir = tmp_path / job["jobs_dir"] / job["job_name"]
    for trial_dir in (path for path in job_dir.iterdir() if path.is_dir()):
        _write_trial(
            trial_dir,
            [{"questionId": "decision", "value": "unknown"}],
            task_path=job["task_path"],
        )

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text())

    assert persisted["arms"]["matched"]["valid_response_rate"] == 0.95
    assert report.status == "FAIL"
    assert report.claim_allowed is False
    assert persisted["comparisons"]["shuffled"]["brier"]["case_count"] == 19
    assert any("case-00/matched" in reason for reason in report.reasons)


def test_matched_can_be_better_than_controls_but_too_wrong_to_pass(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="absolute-quality", case_count=30
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for record in manifest["jobs"]:
        case_index = int(record["case_id"].split("-")[1])
        majority = OPTIONS[case_index % 2]
        minority = OPTIONS[(case_index + 1) % 2]
        job_dir = tmp_path / record["jobs_dir"] / record["job_name"]
        choices = (
            [majority] * 2 + [minority] * 8
            if record["arm"] == "matched"
            else [minority] * 10
        )
        for trial_dir, choice in zip(
            sorted(path for path in job_dir.iterdir() if path.is_dir()),
            choices,
            strict=True,
        ):
            _write_trial(
                trial_dir,
                [{"questionId": "decision", "value": choice}],
                task_path=record["task_path"],
            )

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text())

    assert persisted["arms"]["matched"]["mean_brier"] > 0.25
    assert all(
        persisted["comparisons"][control]["brier"]["lower"] > 0
        for control in ("shuffled", "none")
    )
    assert report.status == "HOLD"
    assert any("absolute Brier" in reason for reason in report.reasons)


def test_absolute_calibration_error_blocks_overconfident_prediction(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="calibration-quality", case_count=30
    )
    labels = json.loads(labels_path.read_text())
    for case in labels["cases"]:
        option_order = list(case["counts"])
        case["counts"] = {option_order[0]: 55, option_order[1]: 45}
    _write_json(labels_path, labels)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["label_sha256"] = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    _write_json(manifest_path, manifest)

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text())

    assert persisted["arms"]["matched"]["mean_brier"] < 0.25
    assert persisted["arms"]["matched"]["mean_calibration_error"] > 0.15
    assert report.status == "HOLD"
    assert any("calibration" in reason for reason in report.reasons)


def test_negligible_lift_cannot_pass_practical_effect_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="negligible-lift", case_count=30
    )
    from tools.persona_backtest import scoring as scoring_module

    original = scoring_module._comparisons

    def negligible(cases, thresholds):
        result = original(cases, thresholds)
        for control in ("shuffled", "none"):
            for metric in ("brier", "log_loss"):
                result[control][metric].update(
                    mean=1e-12,
                    lower=1e-12,
                    upper=1e-12,
                    case_count=len(cases),
                )
        return result

    monkeypatch.setattr(scoring_module, "_comparisons", negligible)
    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)

    assert report.status == "HOLD"
    assert any("practical" in reason for reason in report.reasons)


def test_gate_threshold_contract_is_preregistered() -> None:
    root = Path(__file__).resolve().parents[2]
    gates = yaml.safe_load(
        (root / "configs/persona-backtest/gates.yaml").read_text(encoding="utf-8")
    )

    assert gates == {
        "stage_a_min_cases": 8,
        "stage_a_max_cases": 12,
        "stage_b_min_cases": 30,
        "min_valid_response_rate": 0.95,
        "min_median_normalized_entropy": 0.10,
        "min_brier_improvement": 0.02,
        "max_matched_mean_brier": 0.25,
        "max_matched_mean_calibration_error": 0.15,
        "bootstrap_resamples": 10000,
        "bootstrap_confidence": 0.95,
        "bootstrap_seed": 20260813,
    }


def test_config_digest_drift_is_integrity_fail(tmp_path: Path) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="config-drift"
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config_path = tmp_path / manifest["jobs"][0]["config_path"]
    config_path.write_text(config_path.read_text() + "# changed\n")

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)

    assert report.status == "FAIL"
    assert any("config_sha256 mismatch" in reason for reason in report.reasons)


def test_task_contract_is_validated_before_labels_are_opened(tmp_path: Path) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="task-before-labels", case_count=1
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task_dir = tmp_path / manifest["jobs"][0]["task_path"]
    questionnaire = task_dir / "input/questionnaire.yaml"
    questionnaire.write_text("questions: []\n", encoding="utf-8")
    changed_digest = task_tree_sha256(task_dir)
    for job in manifest["jobs"]:
        job["task_sha256"] = changed_digest
    _write_json(manifest_path, manifest)
    labels_path.unlink()

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))

    assert report.status == "FAIL"
    assert any("invalid questionnaire" in reason for reason in report.reasons)
    assert not any("labels" in reason for reason in report.reasons)
    assert persisted["integrity"]["label_sha256_match"] is None
    assert persisted["integrity"]["observed_label_sha256"] is None


def test_gate_digest_drift_is_rejected_before_labels_are_opened(
    tmp_path: Path,
) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="gate-drift-before-labels", case_count=1
    )
    gates = tmp_path / "configs/persona-backtest/gates.yaml"
    gates.write_bytes(gates.read_bytes() + b"\n# changed after prepare\n")
    labels_path.unlink()

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))

    assert report.status == "FAIL"
    assert any("gates sha256 mismatch" in reason for reason in report.reasons)
    assert not any("labels" in reason for reason in report.reasons)
    assert persisted["integrity"]["label_sha256_match"] is None
    assert persisted["integrity"]["observed_label_sha256"] is None


def test_persona_digest_drift_is_rejected_before_labels_are_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        scoring_module, "validate_run_provenance", real_validate_run_provenance
    )
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path,
        mode="persona-drift-before-labels",
        case_count=2,
        trials=1,
        full_provenance=True,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    persona_path = tmp_path / next(
        job["persona_paths"][0] for job in manifest["jobs"] if job["arm"] == "matched"
    )
    persona_path.write_bytes(persona_path.read_bytes() + b"persona_id: mallory\n")
    labels_path.unlink()

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))

    assert report.status == "FAIL"
    assert any("persona sha256 mismatch" in reason for reason in report.reasons)
    assert not any("labels" in reason for reason in report.reasons)
    assert persisted["integrity"]["label_sha256_match"] is None
    assert persisted["integrity"]["observed_label_sha256"] is None


def test_score_rejects_tampered_prediction_provenance_before_opening_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        scoring_module, "validate_run_provenance", real_validate_run_provenance
    )
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path,
        mode="provenance-integration",
        case_count=30,
        trials=5,
        full_provenance=True,
    )
    assert score_run(run_dir, labels_path, report_path, repo_root=tmp_path).status == (
        "PASS"
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    matched = next(
        job
        for job in manifest["jobs"]
        if job["case_id"] == "case-00" and job["arm"] == "matched"
    )
    matched_trials = sorted(
        path
        for path in (tmp_path / matched["jobs_dir"] / matched["job_name"]).iterdir()
        if path.is_dir()
    )
    shuffled = next(
        job
        for job in manifest["jobs"]
        if job["case_id"] == "case-00" and job["arm"] == "shuffled"
    )
    shuffled_trials = sorted(
        path
        for path in (tmp_path / shuffled["jobs_dir"] / shuffled["job_name"]).iterdir()
        if path.is_dir()
    )
    labels_path.unlink()

    def assert_rejected_and_restore(mutations: dict[Path, bytes]) -> None:
        report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)
        persisted = json.loads(report_path.read_text(encoding="utf-8"))
        assert report.status == "FAIL"
        assert report.claim_allowed is False
        assert persisted["integrity"]["execution_provenance"]["ok"] is False
        assert persisted["integrity"]["label_sha256_match"] is None
        assert persisted["integrity"]["observed_label_sha256"] is None
        assert any("execution provenance" in reason for reason in report.reasons)
        assert not any("labels" in reason for reason in report.reasons)
        for path, original in mutations.items():
            path.write_bytes(original)

    result_path = matched_trials[0] / "result.json"
    original = result_path.read_bytes()
    result = json.loads(original)
    result["agent_info"]["version"] = "0.144.0"
    _write_json(result_path, result)
    assert_rejected_and_restore({result_path: original})

    reward_path = matched_trials[0] / "verifier/reward.txt"
    original = reward_path.read_bytes()
    reward_path.write_text("0\n", encoding="utf-8")
    assert_rejected_and_restore({reward_path: original})

    task_file = tmp_path / matched["task_path"] / "instruction.md"
    original = task_file.read_bytes()
    task_file.write_bytes(original + b"edited after execution\n")
    assert_rejected_and_restore({task_file: original})

    first = matched_trials[0] / "artifacts/app/output/survey_result.json"
    second = shuffled_trials[-1] / "artifacts/app/output/survey_result.json"
    first_bytes = first.read_bytes()
    second_bytes = second.read_bytes()
    assert first_bytes != second_bytes
    first.write_bytes(second_bytes)
    second.write_bytes(first_bytes)
    assert_rejected_and_restore({first: first_bytes, second: second_bytes})


def test_manifest_pin_drift_is_integrity_fail(tmp_path: Path) -> None:
    run_dir, labels_path, report_path = _materialize_scoring_fixture(
        tmp_path, mode="pin-drift"
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["pins"]["model"] = "openai/not-the-pinned-model"
    _write_json(manifest_path, manifest)

    report = score_run(run_dir, labels_path, report_path, repo_root=tmp_path)

    assert report.status == "FAIL"
    assert any("pins" in reason for reason in report.reasons)
