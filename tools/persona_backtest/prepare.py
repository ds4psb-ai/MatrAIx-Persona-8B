"""Materialize label-free Harbor tasks and pinned backtest job configurations."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml

from tools.persona_backtest.models import (
    REPO_ROOT,
    CaseSpec,
    CasesSpec,
    load_cases,
    load_labels,
)
from tools.persona_backtest.provenance import task_tree_sha256
from tools.persona_backtest.policy import load_gate_policy


_ARM_ORDER = ("matched", "shuffled", "none")
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERIFIER_FILES = ("test.sh", "test_state.py", "verifier_env.sh")
_EXPECTED_PINS: Mapping[str, object] = {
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


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One prepared case/arm job, with every path relative to the repository."""

    case_id: str
    arm: str
    donor_case_id: str | None
    job_name: str
    jobs_dir: Path
    task_path: Path
    task_sha256: str
    config_path: Path
    config_sha256: str
    expected_trials: int
    persona_paths: tuple[Path, ...]
    persona_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "persona_paths", tuple(self.persona_paths))
        object.__setattr__(self, "persona_sha256", tuple(self.persona_sha256))


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Portable description of prepared work without historical label values."""

    schema_version: str
    experiment_id: str
    pins: Mapping[str, object]
    seed: int
    concurrency: int
    gates_sha256: str
    label_sha256: str
    jobs: tuple[JobRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pins", MappingProxyType(dict(self.pins)))
        object.__setattr__(self, "jobs", tuple(self.jobs))


def prepare_run(
    cases_path: Path,
    labels_path: Path,
    run_dir: Path,
    seed: int,
    concurrency: int,
    repo_root: Path = REPO_ROOT,
) -> RunManifest:
    """Validate sealed inputs and atomically publish label-free Harbor work."""
    root = repo_root.expanduser().resolve()
    destination = _resolve_run_dir(run_dir, root)
    _validate_empty_destination(destination)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(concurrency, bool)
        or not isinstance(concurrency, int)
        or concurrency <= 0
    ):
        raise ValueError("concurrency must be a positive integer")

    cases = load_cases(cases_path, repo_root=root)
    _validate_identifier(cases.experiment_id, "experiment_id")
    for case in cases.cases:
        _validate_identifier(case.case_id, "case_id")
    persona_digests = _snapshot_persona_digests(cases)

    label_source = labels_path.expanduser().resolve()
    try:
        labels_bytes = label_source.read_bytes()
    except OSError as exc:
        raise ValueError(f"unable to read labels JSON: {label_source}") from exc
    load_labels(label_source, cases)
    try:
        if label_source.read_bytes() != labels_bytes:
            raise ValueError("labels changed while prepare was validating them")
    except OSError as exc:
        raise ValueError(f"unable to re-read labels JSON: {label_source}") from exc

    pins = _load_pins(root)
    _, gates_sha256 = load_gate_policy(root / "configs/persona-backtest/gates.yaml")
    label_sha256 = hashlib.sha256(labels_bytes).hexdigest()
    donors = _cyclic_donors(
        tuple(case.case_id for case in cases.cases),
        seed=seed,
    )
    if any(target == donor for target, donor in donors.items()):
        raise ValueError("shuffled persona donor must differ from target case")

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.prepare-",
            dir=destination.parent,
        )
    )
    try:
        manifest = _materialize(
            staging=staging,
            destination=destination,
            root=root,
            cases=cases,
            persona_digests=persona_digests,
            pins=pins,
            gates_sha256=gates_sha256,
            label_sha256=label_sha256,
            seed=seed,
            concurrency=concurrency,
            donors=donors,
        )
        _verify_persona_digests(persona_digests)
        if destination.exists():
            destination.rmdir()
        os.replace(staging, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _materialize(
    *,
    staging: Path,
    destination: Path,
    root: Path,
    cases: CasesSpec,
    persona_digests: Mapping[Path, str],
    pins: Mapping[str, object],
    gates_sha256: str,
    label_sha256: str,
    seed: int,
    concurrency: int,
    donors: Mapping[str, str],
) -> RunManifest:
    run_relative = destination.relative_to(root)
    case_by_id = {case.case_id: case for case in cases.cases}
    task_paths: dict[str, Path] = {}
    task_digests: dict[str, str] = {}
    for case in cases.cases:
        task_relative = run_relative / "tasks" / case.case_id
        task_paths[case.case_id] = task_relative
        staging_task = staging / "tasks" / case.case_id
        _write_task(staging_task, case, root)
        task_digests[case.case_id] = task_tree_sha256(staging_task)

    records: list[JobRecord] = []
    jobs_relative = run_relative / "jobs"
    for case in cases.cases:
        cohort_size = len(case.matched_personas)
        for arm in _ARM_ORDER:
            donor_case_id: str | None
            personas: tuple[Path, ...]
            if arm == "matched":
                donor_case_id = case.case_id
                donor_personas = case.matched_personas
                personas = tuple(path.relative_to(root) for path in donor_personas)
            elif arm == "shuffled":
                donor_case_id = donors[case.case_id]
                donor_personas = case_by_id[donor_case_id].matched_personas
                personas = tuple(path.relative_to(root) for path in donor_personas)
            else:
                donor_case_id = None
                personas = ()
            persona_sha256 = tuple(
                persona_digests[(root / path).resolve()] for path in personas
            )

            job_name = f"{cases.experiment_id}__{case.case_id}__{arm}"
            config_relative = run_relative / "configs" / f"{case.case_id}.{arm}.yaml"
            config_payload = _job_config(
                job_name=job_name,
                jobs_dir=jobs_relative,
                task_path=task_paths[case.case_id],
                arm=arm,
                persona_paths=personas,
                cohort_size=cohort_size,
                concurrency=concurrency,
                pins=pins,
            )
            config_bytes = yaml.safe_dump(
                config_payload,
                sort_keys=False,
                allow_unicode=True,
                width=1000,
            ).encode("utf-8")
            staging_config = staging / "configs" / f"{case.case_id}.{arm}.yaml"
            _atomic_write_bytes(staging_config, config_bytes)
            records.append(
                JobRecord(
                    case_id=case.case_id,
                    arm=arm,
                    donor_case_id=donor_case_id,
                    job_name=job_name,
                    jobs_dir=jobs_relative,
                    task_path=task_paths[case.case_id],
                    task_sha256=task_digests[case.case_id],
                    config_path=config_relative,
                    config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                    expected_trials=cohort_size,
                    persona_paths=personas,
                    persona_sha256=persona_sha256,
                )
            )

    manifest = RunManifest(
        schema_version=cases.schema_version,
        experiment_id=cases.experiment_id,
        pins=pins,
        seed=seed,
        concurrency=concurrency,
        gates_sha256=gates_sha256,
        label_sha256=label_sha256,
        jobs=tuple(records),
    )
    manifest_bytes = (
        json.dumps(
            _manifest_payload(manifest),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(staging / "manifest.json", manifest_bytes)
    return manifest


def _write_task(task_dir: Path, case: CaseSpec, root: Path) -> None:
    context = case.context.rstrip() + "\n"
    instruction = (
        "# Historical decision simulation\n\n"
        "Read the supplied context and answer the decision question. "
        "Select exactly one listed option and submit its option id. "
        "Do not invent or substitute an answer outside the list.\n"
    )
    questionnaire = {
        "schemaVersion": "1.0",
        "id": "persona_backtest_decision",
        "title": "Historical decision simulation",
        "questions": [
            {
                "id": "decision",
                "prompt": case.question,
                "type": "single_choice",
                "required": True,
                "options": [
                    {"id": option.option_id, "label": option.label}
                    for option in case.options
                ],
            }
        ],
    }
    questionnaire_bytes = yaml.safe_dump(
        questionnaire,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
    ).encode("utf-8")
    task_toml = f"""version = "1.0"
artifacts = ["/app/output"]

[task]
name = "application/persona-backtest-{case.case_id}"

[metadata]
difficulty = "easy"
type = "survey"
domain = "research"
tags = ["persona-backtest", "blind-backtest"]

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 600.0

[environment]
definition = "application/shared-survey-form"
build_timeout_sec = 600.0
cpus = 1
memory_mb = 2048
storage_mb = 10240
gpus = 0
"""
    _atomic_write_bytes(task_dir / "input" / "context.md", context.encode())
    _atomic_write_bytes(task_dir / "input" / "questionnaire.yaml", questionnaire_bytes)
    _atomic_write_bytes(task_dir / "instruction.md", instruction.encode())
    _atomic_write_bytes(task_dir / "task.toml", task_toml.encode())

    source_tests = (
        root / "application" / "tasks" / "example-survey_product-feedback" / "tests"
    )
    for name in _VERIFIER_FILES:
        source = source_tests / name
        try:
            data = source.read_bytes()
            mode = stat.S_IMODE(source.stat().st_mode)
        except OSError as exc:
            raise ValueError(f"missing generic survey verifier file: {source}") from exc
        _atomic_write_bytes(task_dir / "tests" / name, data, mode=mode)


def _job_config(
    *,
    job_name: str,
    jobs_dir: Path,
    task_path: Path,
    arm: str,
    persona_paths: tuple[Path, ...],
    cohort_size: int,
    concurrency: int,
    pins: Mapping[str, object],
) -> dict[str, object]:
    common_kwargs = {
        "version": pins["codex_cli"],
        "reasoning_effort": pins["reasoning_effort"],
    }
    if arm == "none":
        agents = [
            {
                "name": "codex",
                "model_name": pins["model"],
                "kwargs": dict(common_kwargs),
            }
        ]
        attempts = cohort_size
    else:
        agents = [
            {
                "name": "persona-codex",
                "model_name": pins["model"],
                "kwargs": {
                    **common_kwargs,
                    "persona_path": path.as_posix(),
                },
            }
            for path in persona_paths
        ]
        attempts = 1

    return {
        "job_name": job_name,
        "jobs_dir": jobs_dir.as_posix(),
        "n_attempts": attempts,
        "timeout_multiplier": 1.0,
        "agent_setup_timeout_multiplier": 3.0,
        "environment_build_timeout_multiplier": 3.0,
        "n_concurrent_trials": concurrency,
        "quiet": False,
        "environment": {"type": "docker", "delete": False},
        "agents": agents,
        "tasks": [{"path": task_path.as_posix()}],
    }


def _manifest_payload(manifest: RunManifest) -> dict[str, object]:
    return {
        "schema_version": manifest.schema_version,
        "experiment_id": manifest.experiment_id,
        "pins": dict(manifest.pins),
        "seed": manifest.seed,
        "concurrency": manifest.concurrency,
        "gates_sha256": manifest.gates_sha256,
        "label_sha256": manifest.label_sha256,
        "jobs": [
            {
                "case_id": job.case_id,
                "arm": job.arm,
                "donor_case_id": job.donor_case_id,
                "job_name": job.job_name,
                "jobs_dir": job.jobs_dir.as_posix(),
                "task_path": job.task_path.as_posix(),
                "task_sha256": job.task_sha256,
                "config_path": job.config_path.as_posix(),
                "config_sha256": job.config_sha256,
                "expected_trials": job.expected_trials,
                "persona_paths": [path.as_posix() for path in job.persona_paths],
                "persona_sha256": list(job.persona_sha256),
            }
            for job in manifest.jobs
        ],
    }


def _cyclic_donors(case_ids: tuple[str, ...], *, seed: int) -> dict[str, str]:
    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)
    return {
        case_id: shuffled[(index + 1) % len(shuffled)]
        for index, case_id in enumerate(shuffled)
    }


def _snapshot_persona_digests(cases: CasesSpec) -> dict[Path, str]:
    paths = {path.resolve() for case in cases.cases for path in case.matched_personas}
    result: dict[Path, str] = {}
    for path in sorted(paths):
        try:
            result[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"unable to read persona file: {path}") from exc
    return result


def _verify_persona_digests(expected: Mapping[Path, str]) -> None:
    for path, digest in expected.items():
        try:
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"unable to re-read persona file: {path}") from exc
        if observed != digest:
            raise ValueError(f"persona changed while prepare was materializing: {path}")


def _load_pins(root: Path) -> Mapping[str, object]:
    path = root / "configs" / "persona-backtest" / "lock.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid persona backtest lock: {path}") from exc
    if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
        raise ValueError(f"persona backtest lock must be a string-keyed object: {path}")
    if raw != dict(_EXPECTED_PINS):
        raise ValueError("persona backtest lock does not match the fixed runtime pins")
    return MappingProxyType(dict(raw))


def _resolve_run_dir(run_dir: Path, root: Path) -> Path:
    candidate = run_dir.expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("run_dir must be inside repo_root") from exc
    if relative == Path("."):
        raise ValueError("run_dir must not be repo_root")
    return resolved


def _validate_empty_destination(destination: Path) -> None:
    if not destination.exists():
        return
    if not destination.is_dir():
        raise ValueError("run_dir exists and is not a directory")
    if any(destination.iterdir()):
        raise ValueError("run_dir already exists and is nonempty")


def _validate_identifier(value: str, name: str) -> None:
    if not _SAFE_IDENTIFIER.fullmatch(value):
        raise ValueError(
            f"{name} must contain only letters, digits, dot, underscore, and hyphen"
        )


def _atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["JobRecord", "RunManifest", "prepare_run"]
