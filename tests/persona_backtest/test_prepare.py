from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task

from tools.persona_backtest import prepare as prepare_module
from tools.persona_backtest.prepare import prepare_run


REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
SENTINEL = "987654321"
ARMS = {"matched", "shuffled", "none"}


@pytest.fixture
def local_run_dir() -> Iterator[Path]:
    run_dir = REPO_ROOT / "persona-backtest-runs" / f"pytest-{uuid4().hex}"
    yield run_dir
    shutil.rmtree(run_dir, ignore_errors=True)


def _load_config(relative_path: Path) -> dict[str, object]:
    payload = yaml.safe_load((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    JobConfig.model_validate(payload)
    return payload


def test_prepare_builds_equal_pinned_arms_without_labels(
    local_run_dir: Path,
) -> None:
    manifest = prepare_run(
        cases_path=FIXTURES / "cases.yaml",
        labels_path=FIXTURES / "labels.json",
        run_dir=local_run_dir,
        seed=20260813,
        concurrency=2,
        repo_root=REPO_ROOT,
    )

    assert manifest.schema_version == "1.0"
    assert manifest.experiment_id == "fixture-v1"
    assert manifest.seed == 20260813
    assert manifest.concurrency == 2
    assert len(manifest.jobs) == 6
    assert {job.case_id for job in manifest.jobs} == {"case-a", "case-b"}
    assert {job.arm for job in manifest.jobs} == ARMS
    assert all(job.expected_trials == 4 for job in manifest.jobs)
    assert (
        manifest.label_sha256
        == hashlib.sha256((FIXTURES / "labels.json").read_bytes()).hexdigest()
    )
    assert manifest.pins["model"] == "openai/gpt-5.6-sol"
    assert manifest.pins["codex_cli"] == "0.145.0"
    assert manifest.pins["reasoning_effort"] == "ultra"
    assert (
        manifest.gates_sha256
        == hashlib.sha256(
            (REPO_ROOT / "configs/persona-backtest/gates.yaml").read_bytes()
        ).hexdigest()
    )

    persisted = json.loads((local_run_dir / "manifest.json").read_text())
    assert set(persisted) == {
        "schema_version",
        "experiment_id",
        "pins",
        "seed",
        "concurrency",
        "gates_sha256",
        "label_sha256",
        "jobs",
    }
    assert "label_path" not in persisted
    assert persisted["label_sha256"] == manifest.label_sha256
    assert len(persisted["jobs"]) == 6
    assert len(list((local_run_dir / "configs").glob("*.yaml"))) == 6
    assert all(
        set(job)
        == {
            "case_id",
            "arm",
            "donor_case_id",
            "job_name",
            "jobs_dir",
            "task_path",
            "task_sha256",
            "config_path",
            "config_sha256",
            "expected_trials",
            "persona_paths",
            "persona_sha256",
        }
        for job in persisted["jobs"]
    )

    for job in manifest.jobs:
        assert not job.config_path.is_absolute()
        assert not job.task_path.is_absolute()
        assert not job.jobs_dir.is_absolute()
        assert all(not path.is_absolute() for path in job.persona_paths)
        assert len(job.persona_sha256) == len(job.persona_paths)
        assert job.persona_sha256 == tuple(
            hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
            for path in job.persona_paths
        )
        config_bytes = (REPO_ROOT / job.config_path).read_bytes()
        assert hashlib.sha256(config_bytes).hexdigest() == job.config_sha256
        task_files = sorted(
            path for path in (REPO_ROOT / job.task_path).rglob("*") if path.is_file()
        )
        task_entries = [
            {
                "path": path.relative_to(REPO_ROOT / job.task_path).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size": len(path.read_bytes()),
            }
            for path in task_files
        ]
        expected_task_sha256 = hashlib.sha256(
            json.dumps(
                task_entries,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        assert job.task_sha256 == expected_task_sha256

        raw = _load_config(job.config_path)
        assert raw["n_concurrent_trials"] == 2
        assert raw["agent_setup_timeout_multiplier"] == 3.0
        assert raw["environment_build_timeout_multiplier"] == 3.0
        assert raw["environment"] == {"type": "docker", "delete": False}
        assert raw["tasks"] == [{"path": job.task_path.as_posix()}]
        assert raw["jobs_dir"] == job.jobs_dir.as_posix()

        agents = raw["agents"]
        assert isinstance(agents, list)
        for agent in agents:
            assert agent["model_name"] == "openai/gpt-5.6-sol"
            assert agent["kwargs"]["version"] == "0.145.0"
            assert agent["kwargs"]["reasoning_effort"] == "ultra"

        if job.arm == "none":
            assert job.donor_case_id is None
            assert job.persona_paths == ()
            assert raw["n_attempts"] == 4
            assert len(agents) == 1
            assert agents[0]["name"] == "codex"
            assert "persona_path" not in agents[0]["kwargs"]
        else:
            assert raw["n_attempts"] == 1
            assert len(agents) == 4
            assert all(agent["name"] == "persona-codex" for agent in agents)
            assert (
                tuple(Path(agent["kwargs"]["persona_path"]) for agent in agents)
                == job.persona_paths
            )
            if job.arm == "matched":
                assert job.donor_case_id == job.case_id
            else:
                assert job.donor_case_id is not None
                assert job.donor_case_id != job.case_id

    generated_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in local_run_dir.rglob("*")
        if path.is_file()
    )
    assert SENTINEL not in generated_text


def test_prepare_materializes_minimal_shared_survey_tasks(
    local_run_dir: Path,
) -> None:
    prepare_run(
        cases_path=FIXTURES / "cases.yaml",
        labels_path=FIXTURES / "labels.json",
        run_dir=local_run_dir,
        seed=7,
        concurrency=1,
        repo_root=REPO_ROOT,
    )

    for case_id, context, question in (
        (
            "case-a",
            "Users have seen a concise product description and its monthly price.",
            "Which action would you take?",
        ),
        (
            "case-b",
            "Users have seen a second product description and its annual price.",
            "Which action would you take?",
        ),
    ):
        task_dir = local_run_dir / "tasks" / case_id
        assert Task.is_valid_dir(task_dir, disable_verification=False)
        assert {path.name for path in task_dir.iterdir()} == {
            "input",
            "instruction.md",
            "task.toml",
            "tests",
        }
        assert not (task_dir / "solution").exists()
        assert (task_dir / "input" / "context.md").read_text().strip() == context

        questionnaire = yaml.safe_load(
            (task_dir / "input" / "questionnaire.yaml").read_text()
        )
        assert questionnaire == {
            "schemaVersion": "1.0",
            "id": "persona_backtest_decision",
            "title": "Historical decision simulation",
            "questions": [
                {
                    "id": "decision",
                    "prompt": question,
                    "type": "single_choice",
                    "required": True,
                    "options": [
                        {"id": "adopt", "label": "Adopt the product"},
                        {"id": "decline", "label": "Decline the product"},
                    ],
                }
            ],
        }
        instruction = (task_dir / "instruction.md").read_text()
        assert "exactly one" in instruction.lower()
        assert "listed option" in instruction.lower()

        task_toml = tomllib.loads((task_dir / "task.toml").read_text())
        assert task_toml["artifacts"] == ["/app/output"]
        assert task_toml["environment"]["definition"] == (
            "application/shared-survey-form"
        )
        assert set(path.name for path in (task_dir / "tests").iterdir()) == {
            "test.sh",
            "test_state.py",
            "verifier_env.sh",
        }
        assert (task_dir / "tests" / "test.sh").stat().st_mode & 0o111


def test_prepare_is_deterministic_and_transactional(local_run_dir: Path) -> None:
    first = prepare_run(
        cases_path=FIXTURES / "cases.yaml",
        labels_path=FIXTURES / "labels.json",
        run_dir=local_run_dir,
        seed=20260813,
        concurrency=3,
        repo_root=REPO_ROOT,
    )
    first_donors = {
        job.case_id: job.donor_case_id for job in first.jobs if job.arm == "shuffled"
    }

    second_dir = local_run_dir.with_name(f"{local_run_dir.name}-second")
    try:
        second = prepare_run(
            cases_path=FIXTURES / "cases.yaml",
            labels_path=FIXTURES / "labels.json",
            run_dir=second_dir,
            seed=20260813,
            concurrency=3,
            repo_root=REPO_ROOT,
        )
        assert {
            job.case_id: job.donor_case_id
            for job in second.jobs
            if job.arm == "shuffled"
        } == first_donors
    finally:
        shutil.rmtree(second_dir, ignore_errors=True)

    with pytest.raises(ValueError, match="nonempty"):
        prepare_run(
            cases_path=FIXTURES / "cases.yaml",
            labels_path=FIXTURES / "labels.json",
            run_dir=local_run_dir,
            seed=20260813,
            concurrency=3,
            repo_root=REPO_ROOT,
        )
    assert (local_run_dir / "manifest.json").read_bytes()


def test_prepare_rejects_unsafe_destinations_and_invalid_concurrency(
    local_run_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="inside repo_root"):
        prepare_run(
            cases_path=FIXTURES / "cases.yaml",
            labels_path=FIXTURES / "labels.json",
            run_dir=tmp_path / "outside",
            seed=1,
            concurrency=1,
            repo_root=REPO_ROOT,
        )
    assert not (tmp_path / "outside").exists()

    with pytest.raises(ValueError, match="positive integer"):
        prepare_run(
            cases_path=FIXTURES / "cases.yaml",
            labels_path=FIXTURES / "labels.json",
            run_dir=local_run_dir,
            seed=1,
            concurrency=0,
            repo_root=REPO_ROOT,
        )
    assert not local_run_dir.exists()


def test_prepare_does_not_publish_when_labels_are_mutated(
    local_run_dir: Path, tmp_path: Path
) -> None:
    labels = json.loads((FIXTURES / "labels.json").read_text())
    labels["experiment_id"] = "different-experiment"
    invalid_labels = tmp_path / "mutated-labels.json"
    invalid_labels.write_text(json.dumps(labels), encoding="utf-8")

    with pytest.raises(ValueError, match="experiment_id"):
        prepare_run(
            cases_path=FIXTURES / "cases.yaml",
            labels_path=invalid_labels,
            run_dir=local_run_dir,
            seed=1,
            concurrency=1,
            repo_root=REPO_ROOT,
        )
    assert not local_run_dir.exists()


def test_prepare_rejects_a_mutated_shuffle_that_reuses_the_target(
    local_run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def self_donors(case_ids: tuple[str, ...], *, seed: int) -> dict[str, str]:
        del seed
        return {case_id: case_id for case_id in case_ids}

    monkeypatch.setattr(prepare_module, "_cyclic_donors", self_donors)
    with pytest.raises(ValueError, match="donor must differ"):
        prepare_run(
            cases_path=FIXTURES / "cases.yaml",
            labels_path=FIXTURES / "labels.json",
            run_dir=local_run_dir,
            seed=20260813,
            concurrency=1,
            repo_root=REPO_ROOT,
        )
    assert not local_run_dir.exists()
