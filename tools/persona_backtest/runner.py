"""Run prepared persona backtest jobs through Harbor with Codex OAuth."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from tools.persona_backtest.policy import validate_gate_digest
from tools.persona_backtest.provenance import (
    seal_job_provenance,
    task_tree_sha256,
    validate_job_provenance,
    write_prediction_commitment,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_KEYS = {
    "schema_version",
    "experiment_id",
    "pins",
    "seed",
    "concurrency",
    "gates_sha256",
    "label_sha256",
    "jobs",
}
_JOB_KEYS = {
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
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SENSITIVE_ENV_MARKERS = (
    "LABEL",
    "GROUND_TRUTH",
    "OUTCOME",
    "ACTUAL",
    "ANSWER",
)
_SENSITIVE_CONFIG_KEYS = {
    "label",
    "labels",
    "label_path",
    "labels_path",
    "outcome",
    "outcomes",
    "ground_truth",
    "actual",
}


CommandRunner = Callable[..., subprocess.CompletedProcess[Any]]


@dataclass(frozen=True, slots=True)
class _PreparedJob:
    case_id: str
    arm: str
    donor_case_id: str | None
    job_name: str
    jobs_dir: Path
    task_path: Path
    task_sha256: str
    config_path: Path
    config_argument: str
    expected_trials: int
    persona_paths: tuple[Path, ...]
    persona_sha256: tuple[str, ...]

    @property
    def output_dir(self) -> Path:
        return self.jobs_dir / self.job_name


def run_jobs(
    run_dir: Path,
    resume: bool = False,
    repo_root: Path | None = None,
    command_runner: CommandRunner = subprocess.run,
) -> int:
    """Run every prepared Harbor job serially and verify its real artifacts.

    Manifest, pin, path, and configuration validation is completed for the
    entire run before the first subprocess starts.  A zero subprocess status is
    necessary but not sufficient: Harbor's job and per-trial artifacts must
    prove that the expected work finished.
    """
    root = (repo_root or REPO_ROOT).expanduser().resolve()
    destination = run_dir.expanduser().resolve()
    _require_inside(destination, root, "run_dir")
    manifest, jobs = _preflight(destination, root)

    state: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": manifest["experiment_id"],
        "resume": bool(resume),
        "status": "running",
        "started_at": _timestamp(),
        "updated_at": None,
        "finished_at": None,
        "jobs": [],
    }
    state_path = destination / "run-state.json"

    for job in jobs:
        if (
            resume
            and _completion_error(job, destination, root, require_receipt=True) is None
        ):
            receipt_report = validate_job_provenance(
                destination,
                job.job_name,
                repo_root=root,
                require_receipt=True,
            )
            now = _timestamp()
            state["jobs"].append(
                {
                    "case_id": job.case_id,
                    "arm": job.arm,
                    "job_name": job.job_name,
                    "status": "skipped",
                    "started_at": None,
                    "finished_at": now,
                    "return_code": 0,
                    "receipt_sha256": receipt_report.commitment_sha256,
                }
            )
            state["updated_at"] = now
            _atomic_write_json(state_path, state)
            continue

        if job.output_dir.exists() or job.output_dir.is_symlink():
            _archive_output(job.output_dir)
        receipt_path = destination / "receipts" / f"{job.job_name}.json"
        if receipt_path.exists() or receipt_path.is_symlink():
            _archive_output(receipt_path)

        entry: dict[str, Any] = {
            "case_id": job.case_id,
            "arm": job.arm,
            "job_name": job.job_name,
            "status": "running",
            "started_at": _timestamp(),
            "finished_at": None,
            "return_code": None,
        }
        state["jobs"].append(entry)
        state["updated_at"] = entry["started_at"]
        _atomic_write_json(state_path, state)

        command = [
            "uv",
            "run",
            "--no-sync",
            "harbor",
            "run",
            "-c",
            job.config_argument,
            "--yes",
        ]
        env = _oauth_environment()
        process_error: str | None = None
        try:
            completed = command_runner(
                command,
                cwd=root,
                env=env,
                check=False,
            )
            return_code = int(completed.returncode)
        except OSError as exc:
            return_code = 1
            process_error = f"unable to launch Harbor: {exc}"

        if return_code == 0:
            incomplete = _completion_error(
                job, destination, root, require_receipt=False
            )
            if incomplete is not None:
                return_code = 1
                process_error = (
                    "Harbor returned zero but the expected output is incomplete"
                )
            else:
                try:
                    receipt = seal_job_provenance(
                        destination,
                        job.job_name,
                        repo_root=root,
                    )
                except (OSError, ValueError) as exc:
                    return_code = 1
                    process_error = f"unable to seal job receipt: {exc}"
                else:
                    entry["receipt_sha256"] = receipt["root_sha256"]

        finished_at = _timestamp()
        entry["status"] = "completed" if return_code == 0 else "failed"
        entry["finished_at"] = finished_at
        entry["return_code"] = return_code
        if process_error is not None:
            entry["error"] = process_error
        state["updated_at"] = finished_at

        if return_code != 0:
            state["status"] = "failed"
            state["finished_at"] = finished_at
            _atomic_write_json(state_path, state)
            return return_code

        _atomic_write_json(state_path, state)

    try:
        commitment = write_prediction_commitment(destination, repo_root=root)
    except (OSError, ValueError) as exc:
        finished_at = _timestamp()
        state["status"] = "failed"
        state["updated_at"] = finished_at
        state["finished_at"] = finished_at
        state["error"] = f"unable to finalize prediction commitment: {exc}"
        _atomic_write_json(state_path, state)
        return 1

    finished_at = _timestamp()
    state["status"] = "completed"
    state["updated_at"] = finished_at
    state["finished_at"] = finished_at
    state["prediction_commitment_sha256"] = commitment["root_sha256"]
    _atomic_write_json(state_path, state)
    return 0


def _preflight(
    run_dir: Path, root: Path
) -> tuple[dict[str, Any], tuple[_PreparedJob, ...]]:
    manifest = _read_json_object(run_dir / "manifest.json", "manifest")
    _require_exact_keys(manifest, _MANIFEST_KEYS, "manifest")
    if manifest["schema_version"] != "1.0":
        raise ValueError("manifest schema_version must be '1.0'")
    _required_text(manifest["experiment_id"], "manifest experiment_id")
    if isinstance(manifest["seed"], bool) or not isinstance(manifest["seed"], int):
        raise ValueError("manifest seed must be an integer")
    if (
        isinstance(manifest["concurrency"], bool)
        or not isinstance(manifest["concurrency"], int)
        or manifest["concurrency"] <= 0
    ):
        raise ValueError("manifest concurrency must be a positive integer")
    validate_gate_digest(
        root / "configs/persona-backtest/gates.yaml",
        manifest["gates_sha256"],
    )
    label_digest = manifest["label_sha256"]
    if (
        not isinstance(label_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", label_digest) is None
    ):
        raise ValueError("manifest label_sha256 must be a lowercase SHA-256 digest")

    lock = _read_json_object(
        root / "configs/persona-backtest/lock.json", "persona backtest lock"
    )
    if lock != dict(_EXPECTED_PINS):
        raise ValueError("persona backtest lock does not match the exact required pins")
    pins = manifest["pins"]
    if not isinstance(pins, dict) or pins != lock:
        raise ValueError("manifest pins do not match the exact persona backtest lock")

    raw_jobs = manifest["jobs"]
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError("manifest jobs must be a nonempty list")
    jobs = tuple(
        _parse_job(raw, index, root, pins) for index, raw in enumerate(raw_jobs)
    )
    names = [job.job_name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("manifest contains duplicate job_name values")
    config_paths = [job.config_path for job in jobs]
    if len(set(config_paths)) != len(config_paths):
        raise ValueError("manifest contains duplicate config_path values")
    return manifest, jobs


def _parse_job(
    value: object,
    index: int,
    root: Path,
    pins: Mapping[str, object],
) -> _PreparedJob:
    if not isinstance(value, dict):
        raise ValueError(f"manifest jobs[{index}] must be an object")
    _require_exact_keys(value, _JOB_KEYS, f"manifest jobs[{index}]")
    case_id = _safe_identifier(value["case_id"], f"jobs[{index}].case_id")
    arm = _required_text(value["arm"], f"jobs[{index}].arm")
    if arm not in {"matched", "shuffled", "none"}:
        raise ValueError(f"jobs[{index}].arm is invalid: {arm!r}")
    job_name = _safe_identifier(value["job_name"], f"jobs[{index}].job_name")
    donor = value["donor_case_id"]
    if donor is not None:
        donor = _safe_identifier(donor, f"jobs[{index}].donor_case_id")
    expected_trials = value["expected_trials"]
    if (
        isinstance(expected_trials, bool)
        or not isinstance(expected_trials, int)
        or expected_trials <= 0
    ):
        raise ValueError(f"jobs[{index}].expected_trials must be a positive integer")

    jobs_dir, _ = _resolve_manifest_path(
        value["jobs_dir"], root, f"jobs[{index}].jobs_dir"
    )
    task_path, _ = _resolve_manifest_path(
        value["task_path"], root, f"jobs[{index}].task_path"
    )
    expected_task_digest = value["task_sha256"]
    if (
        not isinstance(expected_task_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_task_digest) is None
    ):
        raise ValueError(f"jobs[{index}].task_sha256 must be a SHA-256 digest")
    try:
        observed_task_digest = task_tree_sha256(task_path)
    except ValueError as exc:
        raise ValueError(f"invalid task tree for {job_name!r}: {exc}") from exc
    if observed_task_digest != expected_task_digest:
        raise ValueError(f"task tree sha256 mismatch for {job_name!r}")
    config_path, config_argument = _resolve_manifest_path(
        value["config_path"], root, f"jobs[{index}].config_path"
    )
    raw_personas = value["persona_paths"]
    if not isinstance(raw_personas, list):
        raise ValueError(f"jobs[{index}].persona_paths must be a list")
    personas = tuple(
        _resolve_manifest_path(path, root, f"jobs[{index}].persona_paths")[0]
        for path in raw_personas
    )
    raw_persona_digests = value["persona_sha256"]
    if not isinstance(raw_persona_digests, list) or len(raw_persona_digests) != len(
        personas
    ):
        raise ValueError(f"jobs[{index}].persona_sha256 must align with persona_paths")
    persona_digests: list[str] = []
    for persona_index, (persona, digest) in enumerate(
        zip(personas, raw_persona_digests, strict=True)
    ):
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                f"jobs[{index}].persona_sha256[{persona_index}] is invalid"
            )
        try:
            observed = hashlib.sha256(persona.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"unable to read persona file: {persona}") from exc
        if observed != digest:
            raise ValueError(f"persona sha256 mismatch for {job_name!r}")
        persona_digests.append(digest)

    expected_digest = value["config_sha256"]
    if (
        not isinstance(expected_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_digest) is None
    ):
        raise ValueError(f"jobs[{index}].config_sha256 must be a SHA-256 digest")
    try:
        config_bytes = config_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"unable to read job config: {config_path}") from exc
    observed_digest = hashlib.sha256(config_bytes).hexdigest()
    if observed_digest != expected_digest:
        raise ValueError(f"config sha256 mismatch for {job_name!r}")

    job = _PreparedJob(
        case_id=case_id,
        arm=arm,
        donor_case_id=donor,
        job_name=job_name,
        jobs_dir=jobs_dir,
        task_path=task_path,
        task_sha256=expected_task_digest,
        config_path=config_path,
        config_argument=config_argument,
        expected_trials=expected_trials,
        persona_paths=personas,
        persona_sha256=tuple(persona_digests),
    )
    _validate_job_relationships(job, index)
    _validate_job_config(job, config_bytes, pins, root)
    return job


def _validate_job_relationships(job: _PreparedJob, index: int) -> None:
    if job.arm == "none":
        if job.donor_case_id is not None or job.persona_paths:
            raise ValueError(f"jobs[{index}] no-persona arm contains persona data")
    elif job.arm == "matched":
        if job.donor_case_id != job.case_id:
            raise ValueError(f"jobs[{index}] matched donor must equal case_id")
        if len(job.persona_paths) != job.expected_trials:
            raise ValueError(f"jobs[{index}] matched persona count is inconsistent")
    else:
        if job.donor_case_id is None or job.donor_case_id == job.case_id:
            raise ValueError(f"jobs[{index}] shuffled donor must differ from case_id")
        if len(job.persona_paths) != job.expected_trials:
            raise ValueError(f"jobs[{index}] shuffled persona count is inconsistent")


def _validate_job_config(
    job: _PreparedJob,
    config_bytes: bytes,
    pins: Mapping[str, object],
    root: Path,
) -> None:
    try:
        config = yaml.safe_load(config_bytes)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in config for {job.job_name!r}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"config for {job.job_name!r} must be an object")
    sensitive = _find_sensitive_key(config)
    if sensitive is not None:
        raise ValueError(
            f"config for {job.job_name!r} contains answer-bearing key {sensitive!r}"
        )
    if config.get("job_name") != job.job_name:
        raise ValueError(f"config job_name mismatch for {job.job_name!r}")

    configured_jobs_dir, _ = _resolve_manifest_path(
        config.get("jobs_dir"), root, "config jobs_dir"
    )
    if configured_jobs_dir != job.jobs_dir:
        raise ValueError(f"config jobs_dir mismatch for {job.job_name!r}")
    environment = config.get("environment")
    if not isinstance(environment, dict) or environment.get("type") != "docker":
        raise ValueError(f"config environment must be docker for {job.job_name!r}")

    tasks = config.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict):
        raise ValueError(f"config must contain one task for {job.job_name!r}")
    configured_task, _ = _resolve_manifest_path(
        tasks[0].get("path"), root, "config task path"
    )
    if configured_task != job.task_path:
        raise ValueError(f"config task path mismatch for {job.job_name!r}")

    agents = config.get("agents")
    attempts = config.get("n_attempts")
    if not isinstance(agents, list) or not agents:
        raise ValueError(f"config agents must be nonempty for {job.job_name!r}")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0:
        raise ValueError(f"config n_attempts is invalid for {job.job_name!r}")
    if attempts * len(agents) != job.expected_trials:
        raise ValueError(f"config trial count mismatch for {job.job_name!r}")

    configured_personas: list[Path] = []
    expected_agent_name = "codex" if job.arm == "none" else "persona-codex"
    for agent in agents:
        if not isinstance(agent, dict):
            raise ValueError(f"config agent is invalid for {job.job_name!r}")
        if agent.get("name") != expected_agent_name:
            raise ValueError(f"config agent name mismatch for {job.job_name!r}")
        if agent.get("model_name") != pins["model"]:
            raise ValueError(f"config model pin mismatch for {job.job_name!r}")
        kwargs = agent.get("kwargs")
        if not isinstance(kwargs, dict):
            raise ValueError(f"config agent kwargs are invalid for {job.job_name!r}")
        if kwargs.get("version") != pins["codex_cli"]:
            raise ValueError(f"config Codex CLI pin mismatch for {job.job_name!r}")
        if kwargs.get("reasoning_effort") != pins["reasoning_effort"]:
            raise ValueError(f"config reasoning pin mismatch for {job.job_name!r}")
        persona_value = kwargs.get("persona_path")
        if job.arm == "none":
            if persona_value is not None:
                raise ValueError(
                    f"no-persona config contains persona_path for {job.job_name!r}"
                )
        else:
            persona_path, _ = _resolve_manifest_path(
                persona_value,
                root,
                "config persona path",
            )
            configured_personas.append(persona_path)
    if tuple(configured_personas) != job.persona_paths:
        raise ValueError(f"config persona paths mismatch for {job.job_name!r}")


def _completion_error(
    job: _PreparedJob,
    run_dir: Path,
    root: Path,
    *,
    require_receipt: bool,
) -> str | None:
    result_path = job.output_dir / "result.json"
    try:
        result = _read_json_object(result_path, "Harbor job result")
    except ValueError as exc:
        return str(exc)
    if not result.get("finished_at"):
        return "job is not finished"
    if result.get("n_total_trials") != job.expected_trials:
        return "job total trial count does not match the manifest"
    stats = result.get("stats")
    if not isinstance(stats, dict):
        return "job stats are missing"
    if stats.get("n_completed_trials") != job.expected_trials:
        return "job completed trial count does not match the manifest"
    for field in (
        "n_errored_trials",
        "n_running_trials",
        "n_pending_trials",
        "n_cancelled_trials",
    ):
        if stats.get(field, 0) != 0:
            return f"job stats report nonzero {field}"

    try:
        trial_dirs = sorted(path for path in job.output_dir.iterdir() if path.is_dir())
    except OSError as exc:
        return f"unable to inspect Harbor job output: {exc}"
    if len(trial_dirs) != job.expected_trials:
        return "job trial directory count does not match the manifest"
    for trial_dir in trial_dirs:
        try:
            trial = _read_json_object(trial_dir / "result.json", "Harbor trial result")
        except ValueError as exc:
            return str(exc)
        if not trial.get("finished_at"):
            return f"trial {trial_dir.name!r} is not finished"
        if trial.get("exception_info") is not None:
            return f"trial {trial_dir.name!r} contains exception_info"
        if (trial_dir / "exception.txt").exists():
            return f"trial {trial_dir.name!r} contains exception.txt"
        survey = trial_dir / "artifacts/app/output/survey_result.json"
        if not survey.is_file():
            return f"trial {trial_dir.name!r} is missing survey_result.json"
    provenance = validate_job_provenance(
        run_dir,
        job.job_name,
        repo_root=root,
        require_receipt=require_receipt,
    )
    if not provenance.ok:
        return provenance.errors[0]
    return None


def _oauth_environment() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(marker in key.upper() for marker in _SENSITIVE_ENV_MARKERS)
    }
    env.pop("OPENAI_API_KEY", None)
    env["CODEX_FORCE_AUTH_JSON"] = "1"
    env["CODEX_AUTH_JSON_PATH"] = str((Path.home() / ".codex" / "auth.json").resolve())
    return env


def _archive_output(output_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = output_dir.with_name(f"{output_dir.name}.previous-{stamp}")
    suffix = 1
    while candidate.exists() or candidate.is_symlink():
        candidate = output_dir.with_name(f"{output_dir.name}.previous-{stamp}-{suffix}")
        suffix += 1
    output_dir.rename(candidate)
    return candidate


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _resolve_manifest_path(value: object, root: Path, name: str) -> tuple[Path, str]:
    text = _required_text(value, name)
    raw = Path(text).expanduser()
    if ".." in raw.parts:
        raise ValueError(f"{name} must not contain '..'")
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    _require_inside(resolved, root, name)
    argument = str(resolved) if raw.is_absolute() else raw.as_posix()
    return resolved, argument


def _require_inside(path: Path, root: Path, name: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} must be inside repo_root") from exc


def _read_json_object(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid or missing {name}: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], name: str
) -> None:
    observed = set(value)
    missing = sorted(expected - observed)
    unknown = sorted(observed - expected)
    if missing:
        raise ValueError(f"{name} is missing required keys: {missing}")
    if unknown:
        raise ValueError(f"{name} contains unknown keys: {unknown}")


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _safe_identifier(value: object, name: str) -> str:
    text = _required_text(value, name)
    if _SAFE_IDENTIFIER.fullmatch(text) is None:
        raise ValueError(f"{name} contains unsafe characters")
    return text


def _find_sensitive_key(value: object) -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.lower() in _SENSITIVE_CONFIG_KEYS:
                return key
            found = _find_sensitive_key(item)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_sensitive_key(item)
            if found is not None:
                return found
    return None


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
