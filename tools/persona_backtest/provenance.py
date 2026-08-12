"""Verify and commit label-free Harbor execution provenance.

The public validator deliberately reads only the prepared manifest, generated
tasks/configuration, Harbor output, and runner state.  Historical labels are
not an input to this module.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import yaml

from tools.persona_backtest.policy import validate_gate_digest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITMENT_NAME = "prediction-commitment.json"
RECEIPTS_DIR_NAME = "receipts"
_COMMITMENT_FIELDS = {
    "schema_version",
    "algorithm",
    "experiment_id",
    "manifest_sha256",
    "task_tree_sha256",
    "jobs",
    "files",
    "root_sha256",
}
_JOB_FIELDS = {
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
_JOB_RECEIPT_FIELDS = {
    "schema_version",
    "algorithm",
    "experiment_id",
    "case_id",
    "arm",
    "job_name",
    "manifest_sha256",
    "task_sha256",
    "trial_names",
    "files",
    "root_sha256",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class ProvenanceReport:
    """Result of a non-throwing execution-provenance validation."""

    ok: bool
    errors: tuple[str, ...]
    required_jobs: int
    verified_jobs: int
    required_trials: int
    verified_trials: int
    commitment_sha256: str | None


@dataclass(frozen=True, slots=True)
class _AgentSignature:
    name: str
    model_name: str
    version: str
    reasoning_effort: str
    persona_path: str | None


@dataclass(frozen=True, slots=True)
class _JobEvidence:
    case_id: str
    arm: str
    job_name: str
    job_dir: Path
    task_path: Path
    persona_paths: tuple[Path, ...]
    trial_names: tuple[str, ...]
    files: tuple[Path, ...]
    required_trials: int
    verified_trials: int


def task_tree_sha256(task_dir: Path) -> str:
    """Hash every regular task file by relative path, byte digest, and size."""
    tree = task_dir.expanduser().resolve()
    try:
        task_files = sorted(path for path in tree.rglob("*") if path.is_file())
    except OSError as exc:
        raise ValueError(f"unable to inspect task tree {tree}: {exc}") from exc
    if not task_files:
        raise ValueError(f"task tree has no files: {tree}")
    entries: list[dict[str, Any]] = []
    for task_file in task_files:
        if task_file.is_symlink():
            raise ValueError(f"task tree contains symlink: {task_file}")
        try:
            data = task_file.read_bytes()
        except OSError as exc:
            raise ValueError(f"unable to read task file {task_file}: {exc}") from exc
        entries.append(
            {
                "path": task_file.relative_to(tree).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    return hashlib.sha256(_canonical_json(entries)).hexdigest()


def validate_job_provenance(
    run_dir: Path,
    job_name: str,
    *,
    repo_root: Path | None = None,
    require_receipt: bool = False,
) -> ProvenanceReport:
    """Read-only validation of one job and any existing sealed receipt."""
    root, run = _resolve_roots(run_dir, repo_root)
    errors: list[str] = []
    manifest = _read_json_object(run / "manifest.json", "manifest", errors)
    if manifest is None:
        return _report(errors, 0, 0, 0, 0, None)
    _validate_manifest_gate_policy(manifest, root, errors)
    pins = manifest.get("pins")
    if not isinstance(pins, dict):
        errors.append("manifest pins must be an object")
        return _report(errors, 0, 0, 0, 0, None)
    records = _manifest_jobs(manifest, errors)
    matches = [record for record in records if record.get("job_name") == job_name]
    if len(matches) != 1:
        errors.append(f"manifest must contain exactly one job named {job_name!r}")
        return _report(errors, 0, 0, 0, 0, None)

    before = len(errors)
    evidence = _validate_job(matches[0], pins, root, errors)
    receipt_digest: str | None = None
    if evidence is not None:
        receipt = _validate_job_receipt(
            root,
            run,
            manifest,
            evidence,
            errors,
            required=require_receipt,
        )
        if receipt is not None:
            receipt_digest = _text(receipt.get("root_sha256"))
    verified_jobs = int(evidence is not None and len(errors) == before)
    required_trials = _positive_int(matches[0].get("expected_trials")) or 0
    verified_trials = evidence.verified_trials if evidence is not None else 0
    return _report(
        errors,
        1,
        verified_jobs,
        required_trials,
        verified_trials,
        receipt_digest,
    )


def seal_job_provenance(
    run_dir: Path,
    job_name: str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Create-once a path-bound receipt immediately after one job completes.

    If a receipt already exists it is only validated.  It is never silently
    replaced, so resume cannot redefine an earlier evidence boundary.
    """
    root, run = _resolve_roots(run_dir, repo_root)
    errors: list[str] = []
    manifest = _read_json_object(run / "manifest.json", "manifest", errors)
    if manifest is None:
        raise ValueError("cannot seal job receipt: " + "; ".join(errors))
    _validate_manifest_gate_policy(manifest, root, errors)
    pins = manifest.get("pins")
    if not isinstance(pins, dict):
        errors.append("manifest pins must be an object")
        raise ValueError("cannot seal job receipt: " + "; ".join(errors))
    records = _manifest_jobs(manifest, errors)
    matches = [record for record in records if record.get("job_name") == job_name]
    if len(matches) != 1:
        errors.append(f"manifest must contain exactly one job named {job_name!r}")
        raise ValueError("cannot seal job receipt: " + "; ".join(errors))
    evidence = _validate_job(matches[0], pins, root, errors)
    if errors or evidence is None:
        detail = "; ".join(errors) or "job evidence is incomplete"
        raise ValueError(f"cannot seal job receipt: {detail}")

    expected = _build_job_receipt(root, run, manifest, evidence)
    path = _job_receipt_path(run, evidence.job_name)
    if path.exists() or path.is_symlink():
        existing_errors: list[str] = []
        existing = _read_json_object(path, "job receipt", existing_errors)
        if existing is not None:
            _validate_job_receipt_shape(existing, existing_errors)
        if existing_errors or existing != expected:
            detail = "; ".join(existing_errors) or (
                "job receipt does not match current artifacts"
            )
            raise ValueError(f"cannot seal job receipt: {detail}")
        return expected

    _exclusive_write_json(path, expected)
    return expected


def write_prediction_commitment(
    run_dir: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically persist a deterministic commitment for completed predictions.

    This finalizer validates every job and trial first.  It intentionally does
    not require ``run-state.json`` so the runner can commit artifacts before it
    publishes its terminal completed state.
    """
    root, run = _resolve_roots(run_dir, repo_root)
    errors: list[str] = []
    manifest = _read_json_object(run / "manifest.json", "manifest", errors)
    if manifest is None:
        raise ValueError("cannot create prediction commitment: " + "; ".join(errors))
    _validate_manifest_gate_policy(manifest, root, errors)
    pins = manifest.get("pins")
    if not isinstance(pins, dict):
        errors.append("manifest pins must be an object")
        raise ValueError("cannot create prediction commitment: " + "; ".join(errors))
    records = _manifest_jobs(manifest, errors)
    evidence: list[_JobEvidence] = []
    receipts: dict[str, dict[str, Any]] = {}
    for record in records:
        item = _validate_job(record, pins, root, errors)
        if item is not None:
            evidence.append(item)
            receipt = _validate_job_receipt(
                root,
                run,
                manifest,
                item,
                errors,
                required=True,
            )
            if receipt is not None:
                receipts[item.job_name] = receipt
    if errors or len(evidence) != len(records):
        detail = "; ".join(errors) or "not every manifest job was verified"
        raise ValueError(f"cannot create prediction commitment: {detail}")

    if len(receipts) != len(records):
        raise ValueError(
            "cannot create prediction commitment: not every job has a valid receipt"
        )
    commitment = _build_commitment(root, run, manifest, evidence, receipts)
    _atomic_write_json(run / COMMITMENT_NAME, commitment)
    return commitment


def validate_run_provenance(
    run_dir: Path,
    *,
    repo_root: Path | None = None,
) -> ProvenanceReport:
    """Validate all required trials, terminal state, and the saved commitment."""
    root, run = _resolve_roots(run_dir, repo_root)
    errors: list[str] = []
    manifest = _read_json_object(run / "manifest.json", "manifest", errors)
    if manifest is None:
        return _report(errors, 0, 0, 0, 0, None)
    _validate_manifest_gate_policy(manifest, root, errors)
    pins = manifest.get("pins")
    if not isinstance(pins, dict):
        errors.append("manifest pins must be an object")
        pins = {}
    records = _manifest_jobs(manifest, errors)
    required_trials = sum(
        _positive_int(record.get("expected_trials")) or 0 for record in records
    )

    evidence: list[_JobEvidence] = []
    receipts: dict[str, dict[str, Any]] = {}
    verified_jobs = 0
    verified_trials = 0
    for record in records:
        before = len(errors)
        item = _validate_job(record, pins, root, errors)
        if item is not None:
            evidence.append(item)
            verified_trials += item.verified_trials
            receipt = _validate_job_receipt(
                root,
                run,
                manifest,
                item,
                errors,
                required=True,
            )
            if receipt is not None:
                receipts[item.job_name] = receipt
            if (
                receipt is not None
                and len(errors) == before
                and item.verified_trials == item.required_trials
            ):
                verified_jobs += 1

    commitment = _read_json_object(
        run / COMMITMENT_NAME, "prediction commitment", errors
    )
    commitment_sha256: str | None = None
    if commitment is not None:
        commitment_sha256 = _validate_commitment_shape(commitment, errors)
        if (
            not errors
            and len(evidence) == len(records)
            and len(receipts) == len(records)
        ):
            try:
                observed = _build_commitment(root, run, manifest, evidence, receipts)
            except (OSError, ValueError) as exc:
                errors.append(f"unable to recompute prediction commitment: {exc}")
            else:
                if commitment != observed:
                    errors.append(
                        "prediction commitment does not match current artifacts"
                    )

    _validate_run_state(
        run,
        manifest,
        records,
        receipts,
        commitment_sha256,
        errors,
    )
    return _report(
        errors,
        len(records),
        verified_jobs,
        required_trials,
        verified_trials,
        commitment_sha256,
    )


def _validate_job(
    record: Mapping[str, Any],
    pins: Mapping[str, Any],
    root: Path,
    errors: list[str],
) -> _JobEvidence | None:
    start_errors = len(errors)
    context = _job_context(record)
    if set(record) != _JOB_FIELDS:
        errors.append(f"{context} manifest job fields are invalid")
        return None
    case_id = _text(record.get("case_id"))
    arm = _text(record.get("arm"))
    job_name = _text(record.get("job_name"))
    expected_trials = _positive_int(record.get("expected_trials"))
    if case_id is None or arm not in {"matched", "shuffled", "none"}:
        errors.append(f"{context} manifest case/arm is invalid")
    if job_name is None:
        errors.append(f"{context} manifest job_name is invalid")
    elif _SAFE_IDENTIFIER.fullmatch(job_name) is None:
        errors.append(f"{context} manifest job_name contains unsafe characters")
    if expected_trials is None:
        errors.append(f"{context} expected_trials must be a positive integer")
    if job_name is None or expected_trials is None or arm is None:
        return None
    context = f"{case_id}/{arm}"

    try:
        jobs_dir = _manifest_path(record.get("jobs_dir"), root, "jobs_dir")
        task_path = _manifest_path(record.get("task_path"), root, "task_path")
        config_path = _manifest_path(record.get("config_path"), root, "config_path")
    except ValueError as exc:
        errors.append(f"{context} {exc}")
        return None
    job_dir = jobs_dir / job_name

    expected_task_digest = _text(record.get("task_sha256"))
    if expected_task_digest is None or _SHA256.fullmatch(expected_task_digest) is None:
        errors.append(f"{context} task_sha256 is invalid")
    else:
        try:
            observed_task_digest = task_tree_sha256(task_path)
        except ValueError as exc:
            errors.append(f"{context} {exc}")
        else:
            if observed_task_digest != expected_task_digest:
                errors.append(f"{context} task tree sha256 mismatch")

    config_bytes = _read_bytes(config_path, f"prepared config for {context}", errors)
    digest = _text(record.get("config_sha256"))
    if config_bytes is not None:
        observed_digest = hashlib.sha256(config_bytes).hexdigest()
        if not digest or observed_digest != digest:
            errors.append(f"{context} prepared config sha256 mismatch")
    prepared_config = _read_yaml_object(
        config_bytes, f"prepared config for {context}", errors
    )

    raw_personas = record.get("persona_paths")
    if not isinstance(raw_personas, list):
        errors.append(f"{context} persona_paths must be a list")
        raw_personas = []
    persona_paths: list[str] = []
    resolved_persona_paths: list[Path] = []
    for index, value in enumerate(raw_personas):
        try:
            resolved = _manifest_path(value, root, f"{context} persona_paths[{index}]")
            persona_paths.append(resolved.relative_to(root).as_posix())
            resolved_persona_paths.append(resolved)
        except ValueError as exc:
            errors.append(str(exc))
    raw_persona_digests = record.get("persona_sha256")
    if not isinstance(raw_persona_digests, list) or len(raw_persona_digests) != len(
        resolved_persona_paths
    ):
        errors.append(f"{context} persona_sha256 must align with persona_paths")
    else:
        for index, (persona, persona_digest) in enumerate(
            zip(resolved_persona_paths, raw_persona_digests, strict=True)
        ):
            if (
                not isinstance(persona_digest, str)
                or _SHA256.fullmatch(persona_digest) is None
            ):
                errors.append(f"{context} persona_sha256[{index}] is invalid")
                continue
            try:
                observed_persona_digest = hashlib.sha256(
                    persona.read_bytes()
                ).hexdigest()
            except OSError as exc:
                errors.append(f"{context} unable to read persona file: {exc}")
                continue
            if observed_persona_digest != persona_digest:
                errors.append(f"{context} persona sha256 mismatch at index {index}")

    expected_configured, expected_trials_signatures = _expected_signatures(
        arm,
        persona_paths,
        expected_trials,
        pins,
        context,
        errors,
    )
    if prepared_config is not None:
        _validate_job_config(
            prepared_config,
            expected_configured,
            expected_trials,
            arm,
            job_name,
            jobs_dir,
            task_path,
            root,
            f"{context} prepared config",
            errors,
        )

    saved_config = _read_json_object(
        job_dir / "config.json", f"{context} saved job config", errors
    )
    if saved_config is not None:
        _validate_job_config(
            saved_config,
            expected_configured,
            expected_trials,
            arm,
            job_name,
            jobs_dir,
            task_path,
            root,
            f"{context} saved job config",
            errors,
        )

    lock = _read_json_object(job_dir / "lock.json", f"{context} Harbor lock", errors)
    lock_checksums: list[str] = []
    if lock is not None:
        trials = lock.get("trials")
        if not isinstance(trials, list) or len(trials) != expected_trials:
            errors.append(f"{context} Harbor lock trial count mismatch")
        else:
            lock_signatures: list[_AgentSignature] = []
            for index, locked in enumerate(trials):
                if not isinstance(locked, dict):
                    errors.append(f"{context} Harbor lock trial {index} is invalid")
                    continue
                locked_task = locked.get("task")
                if not isinstance(locked_task, dict):
                    errors.append(
                        f"{context} Harbor lock trial {index} task is invalid"
                    )
                else:
                    _check_task_path(
                        locked_task.get("path"),
                        task_path,
                        root,
                        f"{context} Harbor lock trial {index}",
                        errors,
                    )
                    raw_digest = _text(locked_task.get("digest"))
                    if raw_digest is None or not raw_digest.startswith("sha256:"):
                        errors.append(
                            f"{context} Harbor lock trial {index} task digest is invalid"
                        )
                    else:
                        checksum = raw_digest.removeprefix("sha256:")
                        if _SHA256.fullmatch(checksum) is None:
                            errors.append(
                                f"{context} Harbor lock trial {index} task digest is invalid"
                            )
                        else:
                            lock_checksums.append(checksum)
                signature = _agent_signature(
                    locked.get("agent"),
                    root,
                    f"{context} Harbor lock trial {index}",
                    errors,
                )
                if signature is not None:
                    lock_signatures.append(signature)
            if Counter(lock_signatures) != Counter(expected_trials_signatures):
                errors.append(f"{context} Harbor lock agent/persona mapping mismatch")

    job_result = _read_json_object(
        job_dir / "result.json", f"{context} job result", errors
    )
    job_id: str | None = None
    if job_result is not None:
        job_id = _text(job_result.get("id"))
        if job_id is None:
            errors.append(f"{context} job result id is missing")
        _validate_job_result(job_result, expected_trials, context, errors)

    try:
        trial_dirs = sorted(path for path in job_dir.iterdir() if path.is_dir())
    except OSError as exc:
        errors.append(f"{context} unable to inspect trial directories: {exc}")
        trial_dirs = []
    if len(trial_dirs) != expected_trials:
        errors.append(
            f"{context} trial directory count mismatch: "
            f"expected {expected_trials}, observed {len(trial_dirs)}"
        )

    observed_signatures: list[_AgentSignature] = []
    observed_checksums: list[str] = []
    verified_trials = 0
    trial_files: list[Path] = []
    for trial_dir in trial_dirs:
        before_trial = len(errors)
        signature, checksum, files = _validate_trial(
            trial_dir,
            task_path,
            job_id,
            pins,
            root,
            context,
            errors,
        )
        trial_files.extend(files)
        if signature is not None:
            observed_signatures.append(signature)
        if checksum is not None:
            observed_checksums.append(checksum)
        if len(errors) == before_trial:
            verified_trials += 1

    if Counter(observed_signatures) != Counter(expected_trials_signatures):
        errors.append(f"{context} trial agent/model/reasoning/persona mapping mismatch")
    if lock_checksums and Counter(observed_checksums) != Counter(lock_checksums):
        errors.append(f"{context} trial task checksums differ from Harbor lock")

    base_files = [
        config_path,
        job_dir / "config.json",
        job_dir / "lock.json",
        job_dir / "result.json",
    ]
    if len(errors) > start_errors:
        # Preserve evidence for counts and diagnostics, but callers never commit
        # an invalid job.
        pass
    return _JobEvidence(
        case_id=case_id or "",
        arm=arm,
        job_name=job_name,
        job_dir=job_dir,
        task_path=task_path,
        persona_paths=tuple(resolved_persona_paths),
        trial_names=tuple(path.name for path in trial_dirs),
        files=tuple(base_files + trial_files),
        required_trials=expected_trials,
        verified_trials=verified_trials,
    )


def _expected_signatures(
    arm: str,
    persona_paths: Sequence[str],
    expected_trials: int,
    pins: Mapping[str, Any],
    context: str,
    errors: list[str],
) -> tuple[list[_AgentSignature], list[_AgentSignature]]:
    model = _text(pins.get("model"))
    version = _text(pins.get("codex_cli"))
    reasoning = _text(pins.get("reasoning_effort"))
    if model is None or version is None or reasoning is None:
        errors.append(f"{context} manifest pins omit model/Codex/reasoning")
        model = model or ""
        version = version or ""
        reasoning = reasoning or ""
    if arm == "none":
        if persona_paths:
            errors.append(f"{context} no-persona arm contains persona paths")
        configured = [_AgentSignature("codex", model, version, reasoning, None)]
        return configured, configured * expected_trials
    if len(persona_paths) != expected_trials:
        errors.append(f"{context} persona count differs from expected_trials")
    configured = [
        _AgentSignature("persona-codex", model, version, reasoning, persona)
        for persona in persona_paths
    ]
    return configured, configured


def _validate_job_config(
    config: Mapping[str, Any],
    expected_agents: Sequence[_AgentSignature],
    expected_trials: int,
    arm: str,
    job_name: str,
    jobs_dir: Path,
    task_path: Path,
    root: Path,
    context: str,
    errors: list[str],
) -> None:
    if config.get("job_name") != job_name:
        errors.append(f"{context} job_name mismatch")
    _check_path(config.get("jobs_dir"), jobs_dir, root, f"{context} jobs_dir", errors)
    tasks = config.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
        errors.append(f"{context} must contain exactly one task")
    else:
        _check_task_path(tasks[0].get("path"), task_path, root, context, errors)
    environment = config.get("environment")
    if not isinstance(environment, dict) or environment.get("type") != "docker":
        errors.append(f"{context} environment is not docker")
    agents = config.get("agents")
    signatures: list[_AgentSignature] = []
    if not isinstance(agents, list):
        errors.append(f"{context} agents must be a list")
    else:
        for index, agent in enumerate(agents):
            signature = _agent_signature(
                agent, root, f"{context} agent {index}", errors
            )
            if signature is not None:
                signatures.append(signature)
    if signatures != list(expected_agents):
        errors.append(f"{context} agent/model/reasoning/persona mapping mismatch")
    attempts = _positive_int(config.get("n_attempts"))
    expected_attempts = expected_trials if arm == "none" else 1
    if attempts != expected_attempts:
        errors.append(f"{context} n_attempts mismatch")


def _validate_job_result(
    result: Mapping[str, Any],
    expected_trials: int,
    context: str,
    errors: list[str],
) -> None:
    if not _text(result.get("finished_at")):
        errors.append(f"{context} job result is unfinished")
    if result.get("n_total_trials") != expected_trials:
        errors.append(f"{context} job total trial count mismatch")
    stats = result.get("stats")
    if not isinstance(stats, dict):
        errors.append(f"{context} job stats are missing")
        return
    if stats.get("n_completed_trials") != expected_trials:
        errors.append(f"{context} job completed trial count mismatch")
    for field in (
        "n_errored_trials",
        "n_running_trials",
        "n_pending_trials",
        "n_cancelled_trials",
    ):
        if stats.get(field, 0) != 0:
            errors.append(f"{context} job stats report nonzero {field}")


def _validate_trial(
    trial_dir: Path,
    expected_task: Path,
    job_id: str | None,
    pins: Mapping[str, Any],
    root: Path,
    job_context: str,
    errors: list[str],
) -> tuple[_AgentSignature | None, str | None, tuple[Path, ...]]:
    context = f"{job_context} trial {trial_dir.name}"
    config_path = trial_dir / "config.json"
    result_path = trial_dir / "result.json"
    survey_path = trial_dir / "artifacts/app/output/survey_result.json"
    reward_path = trial_dir / "verifier/reward.txt"
    structured_path = trial_dir / "verifier/structured_output.json"
    files = [config_path, result_path, survey_path, reward_path, structured_path]

    config = _read_json_object(config_path, f"{context} config", errors)
    signature: _AgentSignature | None = None
    if config is not None:
        if config.get("trial_name") != trial_dir.name:
            errors.append(f"{context} config trial_name mismatch")
        _check_task_path(
            (config.get("task") or {}).get("path")
            if isinstance(config.get("task"), dict)
            else None,
            expected_task,
            root,
            context,
            errors,
        )
        if job_id is None or config.get("job_id") != job_id:
            errors.append(f"{context} config job_id mismatch")
        signature = _agent_signature(config.get("agent"), root, context, errors)

    result = _read_json_object(result_path, f"{context} result", errors)
    checksum: str | None = None
    if result is not None:
        if not _text(result.get("finished_at")):
            errors.append(f"{context} result is unfinished")
        if result.get("exception_info") is not None:
            errors.append(f"{context} result contains exception_info")
        if (trial_dir / "exception.txt").exists():
            errors.append(f"{context} contains exception.txt")
        if result.get("trial_name") != trial_dir.name:
            errors.append(f"{context} result trial_name mismatch")
        task_id = result.get("task_id")
        _check_task_path(
            task_id.get("path") if isinstance(task_id, dict) else None,
            expected_task,
            root,
            context,
            errors,
        )
        checksum_value = _text(result.get("task_checksum"))
        if checksum_value is None or _SHA256.fullmatch(checksum_value) is None:
            errors.append(f"{context} task checksum is invalid")
        else:
            checksum = checksum_value
        if config is None or result.get("config") != config:
            errors.append(f"{context} embedded result config mismatch")
        _validate_agent_info(result.get("agent_info"), signature, pins, context, errors)
        verifier_result = result.get("verifier_result")
        rewards = (
            verifier_result.get("rewards")
            if isinstance(verifier_result, dict)
            else None
        )
        reward = rewards.get("reward") if isinstance(rewards, dict) else None
        if not _is_exact_one(reward):
            errors.append(f"{context} verifier result reward must equal 1")

    survey = _read_json_object(survey_path, f"{context} survey result", errors)
    if survey is not None:
        if not isinstance(survey.get("answers"), list) or not survey["answers"]:
            errors.append(f"{context} survey answers must be nonempty")
        if not isinstance(survey.get("trajectory"), list) or not survey["trajectory"]:
            errors.append(f"{context} survey trajectory must be nonempty")

    reward_bytes = _read_bytes(reward_path, f"{context} verifier reward", errors)
    if reward_bytes is not None:
        try:
            reward_text = reward_bytes.decode("utf-8").strip()
            reward_number = float(reward_text)
        except (UnicodeDecodeError, ValueError):
            reward_number = math.nan
        if not _is_exact_one(reward_number):
            errors.append(f"{context} verifier reward file must equal 1")

    structured = _read_json_object(
        structured_path, f"{context} verifier structured output", errors
    )
    if structured is not None:
        _validate_structured_output(structured, context, errors)
    if survey is not None and structured is not None:
        _validate_decision_evidence(survey, structured, context, errors)

    persona_meta_path = trial_dir / "persona_meta.json"
    if signature is not None and signature.persona_path is not None:
        files.append(persona_meta_path)
        meta = _read_json_object(
            persona_meta_path, f"{context} persona metadata", errors
        )
        if meta is not None:
            try:
                observed_persona = _path_identity(
                    meta.get("persona_path"), root, f"{context} persona metadata"
                )
            except ValueError as exc:
                errors.append(str(exc))
            else:
                if observed_persona != signature.persona_path:
                    errors.append(f"{context} persona metadata path mismatch")
            if meta.get("agent") != "persona-codex":
                errors.append(f"{context} persona metadata agent mismatch")
    elif persona_meta_path.exists():
        errors.append(f"{context} no-persona trial contains persona metadata")

    return signature, checksum, tuple(files)


def _validate_agent_info(
    value: object,
    signature: _AgentSignature | None,
    pins: Mapping[str, Any],
    context: str,
    errors: list[str],
) -> None:
    if not isinstance(value, dict) or signature is None:
        errors.append(f"{context} agent_info is missing")
        return
    if value.get("name") != signature.name:
        errors.append(f"{context} agent_info name mismatch")
    if value.get("version") != signature.version:
        errors.append(f"{context} agent_info Codex version mismatch")
    model_info = value.get("model_info")
    model_pin = _text(pins.get("model")) or ""
    provider, separator, model_name = model_pin.partition("/")
    if not separator or not isinstance(model_info, dict):
        errors.append(f"{context} agent_info model is invalid")
        return
    if model_info.get("provider") != provider or model_info.get("name") != model_name:
        errors.append(f"{context} agent_info model mismatch")


def _validate_structured_output(
    value: Mapping[str, Any], context: str, errors: list[str]
) -> None:
    if (
        value.get("schemaVersion") != "1.0"
        or value.get("artifactType") != "matraix.trial_evaluation"
        or value.get("taskType") != "survey"
    ):
        errors.append(f"{context} verifier structured output contract mismatch")
    presence = value.get("presenceCheck")
    if not isinstance(presence, dict):
        errors.append(f"{context} verifier structured presence check is missing")
    else:
        required = presence.get("requiredArtifacts")
        if (
            presence.get("passed") is not True
            or not isinstance(required, list)
            or "survey_result.json" not in required
            or presence.get("missingArtifacts") != []
        ):
            errors.append(f"{context} verifier structured presence check failed")
    sources = value.get("sourceArtifacts")
    if (
        not isinstance(sources, dict)
        or sources.get("surveyResult") != "/app/output/survey_result.json"
    ):
        errors.append(f"{context} verifier structured source artifact mismatch")
    if not isinstance(value.get("contexts"), list) or not value["contexts"]:
        errors.append(f"{context} verifier structured contexts must be nonempty")
    if not isinstance(value.get("fields"), list) or not value["fields"]:
        errors.append(f"{context} verifier structured fields must be nonempty")


def _validate_decision_evidence(
    survey: Mapping[str, Any],
    structured: Mapping[str, Any],
    context: str,
    errors: list[str],
) -> None:
    """Require one identical decision across output, trajectory, and verifier."""
    defects: list[str] = []
    answers = survey.get("answers")
    decision_answers = (
        [
            answer
            for answer in answers
            if isinstance(answer, dict) and answer.get("questionId") == "decision"
        ]
        if isinstance(answers, list)
        else []
    )
    decision: str | None = None
    if len(decision_answers) != 1:
        defects.append("survey must contain exactly one decision answer")
    else:
        decision = _text(decision_answers[0].get("value"))
        if decision is None:
            defects.append("survey decision must be a nonempty string")

    trajectory = survey.get("trajectory")
    decision_events: list[Mapping[str, Any]] = []
    if isinstance(trajectory, list):
        for event in trajectory:
            if not isinstance(event, dict) or event.get("action") != "answer_question":
                continue
            outcome = event.get("outcome")
            if isinstance(outcome, dict) and outcome.get("questionId") == "decision":
                decision_events.append(event)
    if len(decision_events) != 1:
        defects.append("trajectory must contain exactly one decision answer event")
    else:
        outcome = decision_events[0].get("outcome")
        trajectory_value = (
            _text(outcome.get("value")) if isinstance(outcome, dict) else None
        )
        if trajectory_value is None or trajectory_value != decision:
            defects.append("trajectory decision differs from survey decision")

    verifier_values: list[str | None] = []
    fields = structured.get("fields")
    field_matches: list[Mapping[str, Any]] = []
    if isinstance(fields, list):
        field_matches = [
            field
            for field in fields
            if isinstance(field, dict)
            and field.get("key") == "question.decision.response"
            and field.get("role") == "primary"
        ]
    if len(field_matches) > 1:
        defects.append("verifier contains duplicate primary decision fields")
    elif len(field_matches) == 1:
        verifier_values.append(_text(field_matches[0].get("value")))

    contexts = structured.get("contexts")
    decision_contexts = (
        [
            item
            for item in contexts
            if isinstance(item, dict) and item.get("key") == "question.decision"
        ]
        if isinstance(contexts, list)
        else []
    )
    if len(decision_contexts) > 1:
        defects.append("verifier contains duplicate decision contexts")
    elif len(decision_contexts) == 1:
        facets = decision_contexts[0].get("facets")
        facet_matches = (
            [
                facet
                for facet in facets
                if isinstance(facet, dict)
                and facet.get("key") == "response"
                and facet.get("role") == "primary"
            ]
            if isinstance(facets, list)
            else []
        )
        if len(facet_matches) > 1:
            defects.append("verifier contains duplicate primary decision facets")
        elif len(facet_matches) == 1:
            verifier_values.append(_text(facet_matches[0].get("value")))

    if not verifier_values:
        defects.append("verifier contains no primary decision response")
    elif any(value is None or value != decision for value in verifier_values):
        defects.append("verifier decision differs from survey decision")

    errors.extend(
        f"{context} decision evidence mismatch: {defect}" for defect in defects
    )


def _agent_signature(
    value: object,
    root: Path,
    context: str,
    errors: list[str],
) -> _AgentSignature | None:
    if not isinstance(value, dict):
        errors.append(f"{context} agent configuration is invalid")
        return None
    name = _text(value.get("name"))
    model = _text(value.get("model_name"))
    kwargs = value.get("kwargs")
    if name is None or model is None or not isinstance(kwargs, dict):
        errors.append(f"{context} agent configuration is incomplete")
        return None
    version = _text(kwargs.get("version"))
    reasoning = _text(kwargs.get("reasoning_effort"))
    if version is None or reasoning is None:
        errors.append(f"{context} Codex version/reasoning metadata is missing")
        return None
    persona: str | None = None
    if kwargs.get("persona_path") is not None:
        try:
            persona = _path_identity(
                kwargs.get("persona_path"), root, f"{context} persona path"
            )
        except ValueError as exc:
            errors.append(str(exc))
            return None
    return _AgentSignature(name, model, version, reasoning, persona)


def _job_receipt_path(run: Path, job_name: str) -> Path:
    if _SAFE_IDENTIFIER.fullmatch(job_name) is None:
        raise ValueError("job receipt name contains unsafe characters")
    return run / RECEIPTS_DIR_NAME / f"{job_name}.json"


def _build_job_receipt(
    root: Path,
    run: Path,
    manifest: Mapping[str, Any],
    evidence: _JobEvidence,
) -> dict[str, Any]:
    paths: dict[str, Path] = {}

    def add(path: Path, name: str) -> None:
        resolved = path.resolve()
        relative = _relative_to_root(resolved, root, name)
        if not resolved.is_file() or resolved.is_symlink():
            raise ValueError(f"{name} is missing or not a regular file: {relative}")
        paths[relative] = resolved

    manifest_path = run / "manifest.json"
    add(manifest_path, "job receipt manifest")
    for path in evidence.files:
        add(path, "job receipt evidence")
    for path in evidence.persona_paths:
        add(path, "job receipt persona")
    for tree, name in (
        (evidence.task_path, "job receipt task tree"),
        (evidence.job_dir, "job receipt Harbor output"),
    ):
        try:
            members = sorted(tree.rglob("*"))
        except OSError as exc:
            raise ValueError(f"unable to inspect {name}: {exc}") from exc
        for member in members:
            if member.is_symlink():
                raise ValueError(f"{name} contains symlink: {member}")
            if member.is_file():
                add(member, name)

    files: list[dict[str, Any]] = []
    for relative, path in sorted(paths.items()):
        data = path.read_bytes()
        files.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    manifest_relative = _relative_to_root(manifest_path, root, "job receipt manifest")
    manifest_entry = next(item for item in files if item["path"] == manifest_relative)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "algorithm": "sha256",
        "experiment_id": manifest.get("experiment_id"),
        "case_id": evidence.case_id,
        "arm": evidence.arm,
        "job_name": evidence.job_name,
        "manifest_sha256": manifest_entry["sha256"],
        "task_sha256": task_tree_sha256(evidence.task_path),
        "trial_names": list(evidence.trial_names),
        "files": files,
    }
    payload["root_sha256"] = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return payload


def _validate_job_receipt(
    root: Path,
    run: Path,
    manifest: Mapping[str, Any],
    evidence: _JobEvidence,
    errors: list[str],
    *,
    required: bool,
) -> dict[str, Any] | None:
    try:
        path = _job_receipt_path(run, evidence.job_name)
    except ValueError as exc:
        errors.append(str(exc))
        return None
    if not path.exists() and not path.is_symlink():
        if required:
            errors.append(f"missing job receipt for {evidence.case_id}/{evidence.arm}")
        return None
    receipt = _read_json_object(path, "job receipt", errors)
    if receipt is None:
        return None
    before = len(errors)
    _validate_job_receipt_shape(receipt, errors)
    try:
        expected = _build_job_receipt(root, run, manifest, evidence)
    except (OSError, ValueError) as exc:
        errors.append(f"unable to recompute job receipt: {exc}")
        return None
    if receipt != expected:
        errors.append(
            f"job receipt for {evidence.case_id}/{evidence.arm} "
            "does not match current artifacts"
        )
    if len(errors) != before:
        return None
    return receipt


def _validate_job_receipt_shape(
    receipt: Mapping[str, Any], errors: list[str]
) -> str | None:
    if set(receipt) != _JOB_RECEIPT_FIELDS:
        errors.append("job receipt fields are invalid")
        return None
    if receipt.get("schema_version") != "1.0" or receipt.get("algorithm") != "sha256":
        errors.append("job receipt algorithm/schema mismatch")
    digest = _text(receipt.get("root_sha256"))
    if digest is None or _SHA256.fullmatch(digest) is None:
        errors.append("job receipt root_sha256 is invalid")
        return None
    unsigned = dict(receipt)
    unsigned.pop("root_sha256", None)
    if hashlib.sha256(_canonical_json(unsigned)).hexdigest() != digest:
        errors.append("job receipt root digest is invalid")
    return digest


def _build_commitment(
    root: Path,
    run: Path,
    manifest: Mapping[str, Any],
    evidence: Sequence[_JobEvidence],
    receipts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    paths: dict[str, Path] = {}

    def add(path: Path) -> None:
        resolved = path.resolve()
        relative = _relative_to_root(resolved, root, "commitment file")
        if not resolved.is_file() or resolved.is_symlink():
            raise ValueError(f"commitment file is missing or not regular: {relative}")
        paths[relative] = resolved

    add(run / "manifest.json")
    task_hashes: dict[str, str] = {}
    for item in evidence:
        receipt = receipts.get(item.job_name)
        if receipt is None:
            raise ValueError(f"missing job receipt for {item.job_name!r}")
        receipt_path = _job_receipt_path(run, item.job_name)
        add(receipt_path)
        for path in item.files:
            add(path)
        task_relative = _relative_to_root(item.task_path, root, "task tree")
        if task_relative not in task_hashes:
            entries: list[dict[str, Any]] = []
            try:
                task_files = sorted(
                    path for path in item.task_path.rglob("*") if path.is_file()
                )
            except OSError as exc:
                raise ValueError(
                    f"unable to inspect task tree {task_relative}: {exc}"
                ) from exc
            if not task_files:
                raise ValueError(f"task tree has no files: {task_relative}")
            for task_file in task_files:
                if task_file.is_symlink():
                    raise ValueError(f"task tree contains symlink: {task_file}")
                add(task_file)
                data = task_file.read_bytes()
                entries.append(
                    {
                        "path": task_file.relative_to(item.task_path).as_posix(),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "size": len(data),
                    }
                )
            task_hashes[task_relative] = task_tree_sha256(item.task_path)

    file_entries: list[dict[str, Any]] = []
    for relative, path in sorted(paths.items()):
        data = path.read_bytes()
        file_entries.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    manifest_entry = next(
        item
        for item in file_entries
        if item["path"] == _relative_to_root(run / "manifest.json", root, "manifest")
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "algorithm": "sha256",
        "experiment_id": manifest.get("experiment_id"),
        "manifest_sha256": manifest_entry["sha256"],
        "task_tree_sha256": dict(sorted(task_hashes.items())),
        "jobs": [
            {
                "case_id": item.case_id,
                "arm": item.arm,
                "job_name": item.job_name,
                "trial_names": list(item.trial_names),
                "receipt_path": _relative_to_root(
                    _job_receipt_path(run, item.job_name), root, "job receipt"
                ),
                "receipt_sha256": receipts[item.job_name]["root_sha256"],
            }
            for item in evidence
        ],
        "files": file_entries,
    }
    payload["root_sha256"] = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return payload


def _validate_commitment_shape(
    commitment: Mapping[str, Any], errors: list[str]
) -> str | None:
    if set(commitment) != _COMMITMENT_FIELDS:
        errors.append("prediction commitment fields are invalid")
        return None
    if (
        commitment.get("schema_version") != "1.0"
        or commitment.get("algorithm") != "sha256"
    ):
        errors.append("prediction commitment algorithm/schema mismatch")
    digest = _text(commitment.get("root_sha256"))
    if digest is None or _SHA256.fullmatch(digest) is None:
        errors.append("prediction commitment root_sha256 is invalid")
        return None
    unsigned = dict(commitment)
    unsigned.pop("root_sha256", None)
    observed = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    if observed != digest:
        errors.append("prediction commitment root digest is invalid")
    return digest


def _validate_run_state(
    run: Path,
    manifest: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    receipts: Mapping[str, Mapping[str, Any]],
    commitment_sha256: str | None,
    errors: list[str],
) -> None:
    state = _read_json_object(run / "run-state.json", "run-state", errors)
    if state is None:
        return
    if state.get("schema_version") != "1.0":
        errors.append("run-state schema_version mismatch")
    if state.get("experiment_id") != manifest.get("experiment_id"):
        errors.append("run-state experiment_id mismatch")
    if state.get("status") != "completed" or not _text(state.get("finished_at")):
        errors.append("run-state is not terminally completed")
    if state.get("prediction_commitment_sha256") != commitment_sha256:
        errors.append("run-state prediction commitment digest mismatch")
    jobs = state.get("jobs")
    if not isinstance(jobs, list) or len(jobs) != len(records):
        errors.append("run-state does not cover every manifest job")
        return
    expected = [
        (record.get("case_id"), record.get("arm"), record.get("job_name"))
        for record in records
    ]
    observed: list[tuple[object, object, object]] = []
    for index, job in enumerate(jobs):
        if not isinstance(job, dict):
            errors.append(f"run-state job {index} is invalid")
            continue
        observed.append((job.get("case_id"), job.get("arm"), job.get("job_name")))
        if (
            job.get("status") not in {"completed", "skipped"}
            or job.get("return_code") != 0
            or not _text(job.get("finished_at"))
        ):
            errors.append(f"run-state job {index} is not completed")
        receipt = receipts.get(str(job.get("job_name")))
        expected_receipt = receipt.get("root_sha256") if receipt else None
        if job.get("receipt_sha256") != expected_receipt:
            errors.append(f"run-state job {index} receipt digest mismatch")
    if observed != expected:
        errors.append("run-state job mapping differs from manifest")


def _manifest_jobs(
    manifest: Mapping[str, Any], errors: list[str]
) -> list[dict[str, Any]]:
    raw = manifest.get("jobs")
    if not isinstance(raw, list) or not raw:
        errors.append("manifest jobs must be a nonempty list")
        return []
    records: list[dict[str, Any]] = []
    names: list[str] = []
    for index, value in enumerate(raw):
        if not isinstance(value, dict):
            errors.append(f"manifest job {index} must be an object")
            continue
        records.append(dict(value))
        if isinstance(value.get("job_name"), str):
            names.append(value["job_name"])
    if len(names) != len(set(names)):
        errors.append("manifest contains duplicate job_name values")
    return records


def _validate_manifest_gate_policy(
    manifest: Mapping[str, Any], root: Path, errors: list[str]
) -> None:
    try:
        validate_gate_digest(
            root / "configs/persona-backtest/gates.yaml",
            manifest.get("gates_sha256"),
        )
    except ValueError as exc:
        errors.append(str(exc))


def _resolve_roots(run_dir: Path, repo_root: Path | None) -> tuple[Path, Path]:
    root = (repo_root or REPO_ROOT).expanduser().resolve()
    run = run_dir.expanduser()
    if not run.is_absolute():
        run = root / run
    run = run.resolve()
    _relative_to_root(run, root, "run_dir")
    return root, run


def _manifest_path(value: object, root: Path, name: str) -> Path:
    text = _text(value)
    if text is None:
        raise ValueError(f"{name} must be a nonempty path")
    raw = Path(text).expanduser()
    if ".." in raw.parts:
        raise ValueError(f"{name} must not contain '..'")
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    _relative_to_root(resolved, root, name)
    return resolved


def _path_identity(value: object, root: Path, name: str) -> str:
    path = _manifest_path(value, root, name)
    return path.relative_to(root).as_posix()


def _check_path(
    value: object,
    expected: Path,
    root: Path,
    context: str,
    errors: list[str],
) -> None:
    try:
        observed = _manifest_path(value, root, context)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if observed != expected:
            errors.append(f"{context} path mismatch")


def _check_task_path(
    value: object,
    expected: Path,
    root: Path,
    context: str,
    errors: list[str],
) -> None:
    _check_path(value, expected, root, f"{context} task", errors)


def _relative_to_root(path: Path, root: Path, name: str) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"{name} must be inside repo_root") from exc


def _read_json_object(
    path: Path, name: str, errors: list[str]
) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(f"invalid or missing {name}: {path} ({exc})")
        return None
    if not isinstance(value, dict):
        errors.append(f"{name} must be a JSON object")
        return None
    return value


def _read_yaml_object(
    data: bytes | None, name: str, errors: list[str]
) -> dict[str, Any] | None:
    if data is None:
        return None
    try:
        value = yaml.safe_load(data)
    except yaml.YAMLError as exc:
        errors.append(f"invalid {name}: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{name} must be a YAML object")
        return None
    return value


def _read_bytes(path: Path, name: str, errors: list[str]) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError as exc:
        errors.append(f"invalid or missing {name}: {path} ({exc})")
        return None


def _text(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _is_exact_one(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) == 1.0
    )


def _job_context(record: Mapping[str, Any]) -> str:
    return f"{record.get('case_id', '?')}/{record.get('arm', '?')}"


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    data = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _exclusive_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Create a receipt once; leave any existing evidence byte-for-byte intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise ValueError(f"job receipt already exists: {path}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # A partial create is intentionally not replaced; subsequent validation
        # fails closed rather than silently redefining the evidence boundary.
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _report(
    errors: Sequence[str],
    required_jobs: int,
    verified_jobs: int,
    required_trials: int,
    verified_trials: int,
    commitment_sha256: str | None,
) -> ProvenanceReport:
    unique_errors = tuple(dict.fromkeys(errors))
    return ProvenanceReport(
        ok=not unique_errors,
        errors=unique_errors,
        required_jobs=required_jobs,
        verified_jobs=verified_jobs,
        required_trials=required_trials,
        verified_trials=verified_trials,
        commitment_sha256=commitment_sha256,
    )
