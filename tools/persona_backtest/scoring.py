"""Score completed blind persona backtests and gate prediction claims."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

import yaml

from tools.persona_backtest.policy import (
    EXPECTED_GATES,
    load_gate_policy,
    validate_gate_digest,
)
from tools.persona_backtest.metrics import (
    brier,
    entropy,
    effective_choice_count,
    log_loss,
    paired_bootstrap,
)
from tools.persona_backtest.provenance import (
    ProvenanceReport,
    task_tree_sha256,
    validate_run_provenance,
)


SCHEMA_VERSION = "1.0"
REQUIRED_ARMS = ("matched", "shuffled", "none")
MANIFEST_FIELDS = {
    "schema_version",
    "experiment_id",
    "pins",
    "seed",
    "concurrency",
    "gates_sha256",
    "label_sha256",
    "jobs",
}
PREDICTION_USE = "user_response_prediction"
NON_PREDICTIVE_USES = ("style_variation", "hypothesis_generation")


@dataclass(frozen=True, slots=True)
class ParsedDecision:
    """A single exact option choice or its non-imputed invalid reason."""

    option_id: str | None
    invalid_reason: str | None


@dataclass(frozen=True, slots=True)
class DecisionReport:
    """Machine-readable claim decision written for every scoring path."""

    schema_version: str
    experiment_id: str | None
    status: str
    exit_code: int
    claim_allowed: bool
    reasons: tuple[str, ...]
    allowed_use: tuple[str, ...]
    blocked_use: tuple[str, ...]
    pins: Mapping[str, Any]
    population: Mapping[str, Any]
    arms: Mapping[str, Any]
    cases: tuple[Mapping[str, Any], ...]
    comparisons: Mapping[str, Any]
    thresholds: Mapping[str, Any]
    integrity: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            field.name: _jsonable(getattr(self, field.name)) for field in fields(self)
        }


def parse_decision(trial_dir: Path, allowed_options: set[str]) -> ParsedDecision:
    """Parse exactly one decision answer, without selecting a fallback option."""
    artifact = trial_dir / "artifacts" / "app" / "output" / "survey_result.json"
    try:
        payload = json.loads(artifact.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ParsedDecision(None, "missing_artifact")
    except (OSError, UnicodeError, json.JSONDecodeError):
        return ParsedDecision(None, "malformed_artifact")
    if not isinstance(payload, dict):
        return ParsedDecision(None, "malformed_artifact")
    answers = payload.get("answers")
    if not isinstance(answers, list):
        return ParsedDecision(None, "malformed_artifact")
    decisions = [
        answer
        for answer in answers
        if isinstance(answer, dict) and answer.get("questionId") == "decision"
    ]
    if not decisions:
        return ParsedDecision(None, "missing_decision")
    if len(decisions) != 1:
        return ParsedDecision(None, "duplicate_decision")
    value = decisions[0].get("value")
    if not isinstance(value, str) or not value:
        return ParsedDecision(None, "malformed_decision")
    if value not in allowed_options:
        return ParsedDecision(None, "unknown_option")
    return ParsedDecision(value, None)


def score_run(
    run_dir: Path,
    labels_path: Path,
    report_path: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> DecisionReport:
    """Score one prepared run, persist a report, and return its gate decision."""
    root = (repo_root or Path(__file__).resolve().parents[2]).expanduser().resolve()
    run = _resolve_inside(run_dir, root, "run_dir")
    destination = _resolve_report(report_path or run / "report.json", root)
    integrity_reasons: list[str] = []
    empirical_reasons: list[str] = []
    try:
        thresholds = _load_thresholds(root)
    except ValueError as exc:
        thresholds = dict(EXPECTED_GATES)
        integrity_reasons.append(str(exc))

    manifest = _read_mapping(run / "manifest.json", "manifest", integrity_reasons)
    if manifest and set(manifest) != MANIFEST_FIELDS:
        integrity_reasons.append("manifest fields differ from prepared contract")
    if manifest and manifest.get("schema_version") != SCHEMA_VERSION:
        integrity_reasons.append("manifest schema_version mismatch")
    experiment_id = _text(manifest.get("experiment_id")) if manifest else None
    if manifest and experiment_id is None:
        integrity_reasons.append("manifest experiment_id must be nonempty")
    if manifest and (
        isinstance(manifest.get("seed"), bool)
        or not isinstance(manifest.get("seed"), int)
    ):
        integrity_reasons.append("manifest seed must be an integer")
    if manifest and (
        isinstance(manifest.get("concurrency"), bool)
        or not isinstance(manifest.get("concurrency"), int)
        or manifest["concurrency"] <= 0
    ):
        integrity_reasons.append("manifest concurrency must be a positive integer")
    pins = (
        dict(manifest.get("pins", {})) if isinstance(manifest.get("pins"), dict) else {}
    )
    expected_pins = _load_lock(root, integrity_reasons)
    if pins != expected_pins:
        integrity_reasons.append("manifest pins differ from persona-backtest lock")
    try:
        validate_gate_digest(
            root / "configs/persona-backtest/gates.yaml",
            manifest.get("gates_sha256") if manifest else None,
        )
    except ValueError as exc:
        integrity_reasons.append(str(exc))
    provenance = validate_run_provenance(run, repo_root=root)
    integrity_reasons.extend(
        f"execution provenance: {error}" for error in provenance.errors
    )
    expected_digest = _text(manifest.get("label_sha256")) if manifest else None
    if integrity_reasons:
        return _finish(
            destination,
            status="FAIL",
            reasons=integrity_reasons,
            integrity_failure=True,
            **_empty_payload(
                manifest=manifest,
                experiment_id=experiment_id,
                pins=pins,
                thresholds=thresholds,
                label_digest_match=None,
                expected_digest=expected_digest,
                observed_digest=None,
                provenance=provenance,
            ),
        )

    jobs = manifest.get("jobs")
    if not isinstance(jobs, list):
        integrity_reasons.append("manifest jobs must be a list")
    job_records = (
        _validate_job_records(jobs, root, integrity_reasons)
        if isinstance(jobs, list)
        else []
    )
    case_options = _load_case_options(job_records, root, integrity_reasons)
    if integrity_reasons:
        return _finish(
            destination,
            status="FAIL",
            reasons=integrity_reasons,
            integrity_failure=True,
            **_empty_payload(
                manifest=manifest,
                experiment_id=experiment_id,
                pins=pins,
                thresholds=thresholds,
                label_digest_match=None,
                expected_digest=expected_digest,
                observed_digest=None,
                provenance=provenance,
            ),
        )

    label_bytes = _read_bytes(labels_path, "labels", integrity_reasons)
    observed_digest = (
        hashlib.sha256(label_bytes).hexdigest() if label_bytes is not None else None
    )
    label_digest_match = bool(
        expected_digest and observed_digest and expected_digest == observed_digest
    )
    if not label_digest_match:
        integrity_reasons.append("label_sha256 mismatch")

    empty_payload = _empty_payload(
        manifest=manifest,
        experiment_id=experiment_id,
        pins=pins,
        thresholds=thresholds,
        label_digest_match=label_digest_match,
        expected_digest=expected_digest,
        observed_digest=observed_digest,
        provenance=provenance,
    )
    if integrity_reasons:
        return _finish(
            destination,
            status="FAIL",
            reasons=integrity_reasons,
            integrity_failure=True,
            **empty_payload,
        )

    labels = _load_labels(
        label_bytes or b"", experiment_id, case_options, integrity_reasons
    )
    if integrity_reasons:
        return _finish(
            destination,
            status="FAIL",
            reasons=integrity_reasons,
            integrity_failure=True,
            **empty_payload,
        )

    case_results: dict[str, dict[str, dict[str, Any]]] = {
        case_id: {} for case_id in sorted(case_options)
    }
    complete_jobs = 0
    for record in job_records:
        case_id = record["case_id"]
        arm = record["arm"]
        allowed = set(case_options[case_id])
        job_dir = root / record["jobs_dir"] / record["job_name"]
        choices, invalid, complete = _read_job(
            job_dir,
            int(record["expected_trials"]),
            allowed,
            integrity_reasons,
            case_id,
            arm,
            record,
        )
        complete_jobs += int(complete)
        case_results[case_id][arm] = _case_arm_metrics(
            case_options[case_id], choices, invalid, int(record["expected_trials"])
        )

    if integrity_reasons:
        partial_cases = _case_rows(case_results, labels)
        partial_integrity = {
            "ok": False,
            "label_sha256_match": label_digest_match,
            "expected_label_sha256": expected_digest,
            "observed_label_sha256": observed_digest,
            "required_jobs": len(job_records),
            "complete_jobs": complete_jobs,
            "execution_provenance": _provenance_payload(provenance),
        }
        return _finish(
            destination,
            status="FAIL",
            reasons=integrity_reasons,
            integrity_failure=True,
            population=_population(case_results),
            arms=_arm_summaries(case_results),
            cases=partial_cases,
            **{
                key: value
                for key, value in empty_payload.items()
                if key not in {"population", "arms", "cases", "integrity"}
            },
            integrity=partial_integrity,
        )

    cases = _case_rows(case_results, labels)
    arms = _arm_summaries(case_results)
    _add_arm_losses(arms, cases)
    for case in cases:
        for arm in REQUIRED_ARMS:
            rate = case["arms"][arm]["valid_response_rate"]
            if rate < thresholds["min_valid_response_rate"]:
                integrity_reasons.append(
                    f"{case['case_id']}/{arm} valid response rate below "
                    f"{thresholds['min_valid_response_rate']:.2f}"
                )

    comparisons = _comparisons(cases, thresholds)
    for control in ("shuffled", "none"):
        for metric in ("brier", "log_loss"):
            observed_cases = comparisons[control][metric]["case_count"]
            if observed_cases != len(cases):
                integrity_reasons.append(
                    f"{control}/{metric} comparison lacks full case coverage: "
                    f"{observed_cases}/{len(cases)}"
                )
    if integrity_reasons:
        status = "FAIL"
        reasons = integrity_reasons
        integrity_failure = True
    else:
        for control in ("shuffled", "none"):
            for metric in ("brier", "log_loss"):
                interval = comparisons[control][metric]
                if interval["upper"] < 0.0:
                    empirical_reasons.append(
                        f"matched clearly worse than {control} on {metric}"
                    )
        if empirical_reasons:
            status = "FAIL"
            reasons = empirical_reasons
            integrity_failure = False
        else:
            pass_conditions = [
                len(cases) >= thresholds["stage_b_min_cases"],
                all(
                    comparisons[control][metric]["lower"] > 0.0
                    for control in ("shuffled", "none")
                    for metric in ("brier", "log_loss")
                ),
                all(
                    comparisons[control]["brier"]["lower"]
                    >= thresholds["min_brier_improvement"]
                    for control in ("shuffled", "none")
                ),
                arms["matched"]["mean_brier"] <= thresholds["max_matched_mean_brier"],
                arms["matched"]["mean_calibration_error"]
                <= thresholds["max_matched_mean_calibration_error"],
                arms["matched"]["median_normalized_entropy"]
                >= thresholds["min_median_normalized_entropy"],
            ]
            if all(pass_conditions):
                status = "PASS"
                reasons = ["matched arm passes predictive and diversity gates"]
            else:
                status = "HOLD"
                reasons = _hold_reasons(cases, arms, comparisons, thresholds)
            integrity_failure = False

    return _finish(
        destination,
        experiment_id=experiment_id,
        status=status,
        reasons=reasons,
        integrity_failure=integrity_failure,
        pins=pins,
        population=_population(case_results),
        arms=arms,
        cases=cases,
        comparisons=comparisons,
        thresholds=thresholds,
        integrity={
            "ok": not integrity_reasons,
            "label_sha256_match": label_digest_match,
            "expected_label_sha256": expected_digest,
            "observed_label_sha256": observed_digest,
            "required_jobs": len(job_records),
            "complete_jobs": complete_jobs,
            "execution_provenance": _provenance_payload(provenance),
        },
    )


def _empty_payload(
    *,
    manifest: Mapping[str, Any],
    experiment_id: str | None,
    pins: Mapping[str, Any],
    thresholds: Mapping[str, Any],
    label_digest_match: bool | None,
    expected_digest: str | None,
    observed_digest: str | None,
    provenance: ProvenanceReport,
) -> dict[str, Any]:
    jobs = manifest.get("jobs", []) if isinstance(manifest, Mapping) else []
    required_jobs = len(jobs) if isinstance(jobs, list) else 0
    return {
        "experiment_id": experiment_id,
        "pins": pins,
        "population": {"case_count": 0, "expected_responses": 0, "valid_responses": 0},
        "arms": {},
        "cases": (),
        "comparisons": {},
        "thresholds": thresholds,
        "integrity": {
            "ok": False,
            "label_sha256_match": label_digest_match,
            "expected_label_sha256": expected_digest,
            "observed_label_sha256": observed_digest,
            "required_jobs": required_jobs,
            "complete_jobs": 0,
            "execution_provenance": _provenance_payload(provenance),
        },
    }


def _provenance_payload(report: ProvenanceReport) -> dict[str, Any]:
    return {
        "ok": report.ok,
        "required_jobs": report.required_jobs,
        "verified_jobs": report.verified_jobs,
        "required_trials": report.required_trials,
        "verified_trials": report.verified_trials,
        "commitment_sha256": report.commitment_sha256,
    }


def _validate_job_records(
    jobs: list[Any], root: Path, reasons: list[str]
) -> list[dict[str, Any]]:
    required = {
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
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(jobs):
        if not isinstance(raw, dict) or set(raw) != required:
            reasons.append(f"manifest job {index} has invalid fields")
            continue
        case_id = _text(raw.get("case_id"))
        arm = _text(raw.get("arm"))
        expected = raw.get("expected_trials")
        if not case_id or arm not in REQUIRED_ARMS:
            reasons.append(f"manifest job {index} has invalid case/arm")
            continue
        if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
            reasons.append(f"manifest job {case_id}/{arm} has invalid expected_trials")
            continue
        key = (case_id, arm)
        if key in seen:
            reasons.append(f"duplicate required job {case_id}/{arm}")
            continue
        seen.add(key)
        for path_key in ("jobs_dir", "task_path", "config_path"):
            try:
                _manifest_path(raw[path_key], root, path_key)
            except ValueError as exc:
                reasons.append(str(exc))
        try:
            task_path = _manifest_path(raw["task_path"], root, "task_path")
            observed_task_digest = task_tree_sha256(task_path)
        except (OSError, ValueError):
            reasons.append(f"missing task tree for {case_id}/{arm}")
        else:
            if observed_task_digest != raw.get("task_sha256"):
                reasons.append(f"task_sha256 mismatch for {case_id}/{arm}")
        try:
            config_path = _manifest_path(raw["config_path"], root, "config_path")
            observed = hashlib.sha256(config_path.read_bytes()).hexdigest()
        except (OSError, ValueError):
            reasons.append(f"missing config for {case_id}/{arm}")
        else:
            if observed != raw.get("config_sha256"):
                reasons.append(f"config_sha256 mismatch for {case_id}/{arm}")
        persona_paths = raw.get("persona_paths")
        persona_digests = raw.get("persona_sha256")
        if (
            not isinstance(persona_paths, list)
            or not isinstance(persona_digests, list)
            or len(persona_paths) != len(persona_digests)
        ):
            reasons.append(f"persona_sha256 alignment mismatch for {case_id}/{arm}")
        else:
            for persona_index, (persona_value, persona_digest) in enumerate(
                zip(persona_paths, persona_digests, strict=True)
            ):
                try:
                    persona_path = _manifest_path(persona_value, root, "persona_path")
                    observed_persona = hashlib.sha256(
                        persona_path.read_bytes()
                    ).hexdigest()
                except (OSError, ValueError):
                    reasons.append(
                        f"missing persona for {case_id}/{arm}/{persona_index}"
                    )
                    continue
                if (
                    not isinstance(persona_digest, str)
                    or observed_persona != persona_digest
                ):
                    reasons.append(
                        f"persona_sha256 mismatch for {case_id}/{arm}/{persona_index}"
                    )
        records.append(dict(raw))
    case_ids = sorted({record["case_id"] for record in records})
    expected_keys = {(case_id, arm) for case_id in case_ids for arm in REQUIRED_ARMS}
    for case_id, arm in sorted(expected_keys - seen):
        reasons.append(f"missing required job {case_id}/{arm}")
    if not case_ids:
        reasons.append("manifest contains no cases")
    return records


def _load_case_options(
    records: Sequence[Mapping[str, Any]], root: Path, reasons: list[str]
) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    task_by_case: dict[str, str] = {}
    for record in records:
        case_id = str(record["case_id"])
        task_value = str(record["task_path"])
        if case_id in task_by_case and task_by_case[case_id] != task_value:
            reasons.append(f"case {case_id} uses inconsistent task paths")
            continue
        task_by_case[case_id] = task_value
    for case_id, task_value in sorted(task_by_case.items()):
        try:
            task_dir = _manifest_path(task_value, root, "task_path")
            payload = yaml.safe_load(
                (task_dir / "input" / "questionnaire.yaml").read_text(encoding="utf-8")
            )
            questions = payload["questions"]
            decisions = [
                q
                for q in questions
                if isinstance(q, dict) and q.get("id") == "decision"
            ]
            if len(decisions) != 1:
                raise ValueError("requires exactly one decision question")
            raw_options = decisions[0]["options"]
            options = tuple(
                option["id"]
                for option in raw_options
                if isinstance(option, dict) and isinstance(option.get("id"), str)
            )
            if (
                len(options) < 2
                or len(options) != len(raw_options)
                or len(set(options)) != len(options)
            ):
                raise ValueError("requires unique string decision options")
            result[case_id] = options
        except (OSError, TypeError, KeyError, yaml.YAMLError, ValueError) as exc:
            reasons.append(f"invalid questionnaire for {case_id}: {exc}")
    return result


def _load_labels(
    data: bytes,
    experiment_id: str | None,
    options: Mapping[str, tuple[str, ...]],
    reasons: list[str],
) -> dict[str, dict[str, int]]:
    try:
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("root must be an object")
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("schema_version mismatch")
        if payload.get("experiment_id") != experiment_id:
            raise ValueError("experiment_id mismatch")
        raw_cases = payload["cases"]
        if not isinstance(raw_cases, list):
            raise ValueError("cases must be a list")
        result: dict[str, dict[str, int]] = {}
        for item in raw_cases:
            if not isinstance(item, dict) or set(item) != {"case_id", "counts"}:
                raise ValueError("invalid label case fields")
            case_id = item["case_id"]
            counts = item["counts"]
            if (
                case_id in result
                or case_id not in options
                or not isinstance(counts, dict)
            ):
                raise ValueError("label case coverage mismatch")
            if set(counts) != set(options[case_id]):
                raise ValueError(f"label option coverage mismatch for {case_id}")
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in counts.values()
            ):
                raise ValueError(f"invalid label count for {case_id}")
            if sum(counts.values()) <= 0:
                raise ValueError(f"empty label population for {case_id}")
            result[case_id] = dict(counts)
        if set(result) != set(options):
            raise ValueError("label case coverage mismatch")
        return result
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        reasons.append(f"invalid committed labels: {exc}")
        return {}


def _read_job(
    job_dir: Path,
    expected: int,
    allowed: set[str],
    reasons: list[str],
    case_id: str,
    arm: str,
    record: Mapping[str, Any],
) -> tuple[list[str], Counter[str], bool]:
    saved_config = _read_mapping(job_dir / "config.json", "saved job config", reasons)
    tasks = saved_config.get("tasks") if saved_config else None
    saved_config_matches = bool(
        saved_config.get("job_name") == record["job_name"]
        and saved_config.get("jobs_dir") == record["jobs_dir"]
        and isinstance(tasks, list)
        and len(tasks) == 1
        and isinstance(tasks[0], dict)
        and tasks[0].get("path") == record["task_path"]
    )
    if not saved_config_matches:
        reasons.append(f"saved job config mismatch for {case_id}/{arm}")
    payload = _read_mapping(job_dir / "result.json", "job result", reasons)
    stats = payload.get("stats") if isinstance(payload, dict) else None
    complete = bool(
        saved_config_matches
        and payload.get("finished_at")
        and payload.get("n_total_trials") == expected
        and isinstance(stats, dict)
        and stats.get("n_completed_trials") == expected
        and stats.get("n_errored_trials") == 0
        and stats.get("n_running_trials") == 0
        and stats.get("n_pending_trials") == 0
        and stats.get("n_cancelled_trials") == 0
    )
    if not complete:
        reasons.append(f"incomplete required job {case_id}/{arm}")
    trial_dirs = (
        sorted(
            path
            for path in job_dir.iterdir()
            if path.is_dir() and (path / "config.json").is_file()
        )
        if job_dir.is_dir()
        else []
    )
    if len(trial_dirs) != expected:
        reasons.append(
            f"trial count mismatch for {case_id}/{arm}: expected {expected}, found {len(trial_dirs)}"
        )
    choices: list[str] = []
    invalid: Counter[str] = Counter()
    all_trials_complete = len(trial_dirs) == expected
    for trial_dir in trial_dirs:
        trial_config = _read_mapping(trial_dir / "config.json", "trial config", reasons)
        task_config = trial_config.get("task") if trial_config else None
        if (
            not isinstance(task_config, dict)
            or task_config.get("path") != record["task_path"]
        ):
            all_trials_complete = False
            reasons.append(
                f"trial config task mismatch for {case_id}/{arm}/{trial_dir.name}"
            )
        trial_result = _read_mapping(trial_dir / "result.json", "trial result", reasons)
        if (
            not trial_result.get("finished_at")
            or trial_result.get("exception_info") is not None
        ):
            all_trials_complete = False
            reasons.append(f"incomplete trial {case_id}/{arm}/{trial_dir.name}")
            invalid["incomplete_trial"] += 1
            continue
        parsed = parse_decision(trial_dir, allowed)
        if parsed.option_id is None:
            invalid[parsed.invalid_reason or "invalid_decision"] += 1
        else:
            choices.append(parsed.option_id)
    return choices, invalid, complete and all_trials_complete


def _case_arm_metrics(
    options: Sequence[str],
    choices: Sequence[str],
    invalid: Counter[str],
    expected: int,
) -> dict[str, Any]:
    counts = Counter(choices)
    valid = len(choices)
    probabilities = (
        [counts[option] / valid for option in options]
        if valid
        else [0.0] * len(options)
    )
    if valid:
        entropy_result = entropy(probabilities)
        choice_count = effective_choice_count(entropy_result.value)
    else:
        entropy_result = None
        choice_count = 0.0
    return {
        "expected": expected,
        "valid": valid,
        "invalid": sum(invalid.values()),
        "valid_response_rate": valid / expected,
        "invalid_reasons": dict(sorted(invalid.items())),
        "choice_counts": {option: counts[option] for option in options},
        "probabilities": {
            option: probabilities[index] for index, option in enumerate(options)
        },
        "entropy": entropy_result.value if entropy_result else None,
        "normalized_entropy": entropy_result.normalized if entropy_result else None,
        "effective_choice_count": choice_count,
    }


def _case_rows(
    results: Mapping[str, Mapping[str, dict[str, Any]]],
    labels: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for case_id in sorted(results):
        label_counts = labels.get(case_id)
        arms = results[case_id]
        options = list(next(iter(arms.values()))["probabilities"]) if arms else []
        target = None
        if label_counts:
            total = sum(label_counts.values())
            target = {option: label_counts[option] / total for option in options}
        row_arms: dict[str, Any] = {}
        for arm, metrics in sorted(arms.items()):
            arm_metrics = dict(metrics)
            if target and metrics["valid"]:
                predicted = [metrics["probabilities"][option] for option in options]
                actual = [target[option] for option in options]
                arm_metrics["brier"] = brier(predicted, actual)
                arm_metrics["log_loss"] = log_loss(predicted, actual)
                arm_metrics["calibration_error"] = math.fsum(
                    abs(prediction - truth)
                    for prediction, truth in zip(predicted, actual, strict=True)
                ) / len(options)
            else:
                arm_metrics["brier"] = None
                arm_metrics["log_loss"] = None
                arm_metrics["calibration_error"] = None
            row_arms[arm] = arm_metrics
        rows.append(
            {
                "case_id": case_id,
                "options": options,
                "historical_counts": dict(label_counts) if label_counts else None,
                "historical_distribution": target,
                "arms": row_arms,
            }
        )
    return tuple(rows)


def _arm_summaries(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for arm in REQUIRED_ARMS:
        values = [case[arm] for case in results.values() if arm in case]
        expected = sum(value["expected"] for value in values)
        valid = sum(value["valid"] for value in values)
        invalid_reasons = Counter()
        for value in values:
            invalid_reasons.update(value["invalid_reasons"])
        entropy_values = [
            value["normalized_entropy"]
            for value in values
            if value["normalized_entropy"] is not None
        ]
        choice_counts = [value["effective_choice_count"] for value in values]
        summaries[arm] = {
            "expected_responses": expected,
            "valid_responses": valid,
            "invalid_responses": expected - valid,
            "valid_response_rate": valid / expected if expected else 0.0,
            "invalid_reasons": dict(sorted(invalid_reasons.items())),
            "median_normalized_entropy": statistics.median(entropy_values)
            if entropy_values
            else 0.0,
            "median_effective_choice_count": statistics.median(choice_counts)
            if choice_counts
            else 0.0,
        }
    return summaries


def _population(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    arms = _arm_summaries(results)
    return {
        "case_count": len(results),
        "expected_responses": sum(
            value["expected_responses"] for value in arms.values()
        ),
        "valid_responses": sum(value["valid_responses"] for value in arms.values()),
    }


def _add_arm_losses(arms: dict[str, Any], cases: Sequence[Mapping[str, Any]]) -> None:
    for arm in REQUIRED_ARMS:
        for metric in ("brier", "log_loss", "calibration_error"):
            values = [
                case["arms"][arm][metric]
                for case in cases
                if case["arms"].get(arm, {}).get(metric) is not None
            ]
            arms[arm][f"mean_{metric}"] = (
                math.fsum(values) / len(values) if values else None
            )


def _comparisons(
    cases: Sequence[Mapping[str, Any]], thresholds: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for control in ("shuffled", "none"):
        metrics: dict[str, Any] = {}
        for metric in ("brier", "log_loss"):
            improvements = [
                case["arms"][control][metric] - case["arms"]["matched"][metric]
                for case in cases
                if case["arms"].get(control, {}).get(metric) is not None
                and case["arms"].get("matched", {}).get(metric) is not None
            ]
            if improvements:
                interval = paired_bootstrap(
                    improvements,
                    thresholds["bootstrap_resamples"],
                    thresholds["bootstrap_confidence"],
                    thresholds["bootstrap_seed"],
                )
                metrics[metric] = {
                    "mean": interval.mean,
                    "lower": interval.lower,
                    "upper": interval.upper,
                    "case_count": len(improvements),
                }
            else:
                metrics[metric] = {
                    "mean": None,
                    "lower": None,
                    "upper": None,
                    "case_count": 0,
                }
        result[control] = metrics
    return result


def _hold_reasons(
    cases: Sequence[Mapping[str, Any]],
    arms: Mapping[str, Any],
    comparisons: Mapping[str, Any],
    thresholds: Mapping[str, Any],
) -> list[str]:
    reasons: list[str] = []
    if len(cases) < thresholds["stage_a_min_cases"]:
        reasons.append(
            f"case count below Stage-A minimum {thresholds['stage_a_min_cases']}"
        )
    elif len(cases) <= thresholds["stage_a_max_cases"]:
        reasons.append("Stage-A kill-test cannot authorize prediction")
    if len(cases) < thresholds["stage_b_min_cases"]:
        reasons.append(
            f"case count below Stage-B minimum {thresholds['stage_b_min_cases']}"
        )
    if (
        arms["matched"]["median_normalized_entropy"]
        < thresholds["min_median_normalized_entropy"]
    ):
        reasons.append("matched normalized entropy below threshold")
    for control in ("shuffled", "none"):
        for metric in ("brier", "log_loss"):
            lower = comparisons[control][metric]["lower"]
            if lower is None or lower <= 0.0:
                reasons.append(
                    f"matched improvement not established versus {control} on {metric}"
                )
        if comparisons[control]["brier"]["lower"] < thresholds["min_brier_improvement"]:
            reasons.append(
                f"matched Brier improvement versus {control} is below practical threshold"
            )
    if arms["matched"]["mean_brier"] > thresholds["max_matched_mean_brier"]:
        reasons.append("matched absolute Brier error exceeds quality threshold")
    if (
        arms["matched"]["mean_calibration_error"]
        > thresholds["max_matched_mean_calibration_error"]
    ):
        reasons.append("matched absolute calibration error exceeds quality threshold")
    return reasons or ["predictive gate remains inconclusive"]


def _finish(
    path: Path,
    *,
    experiment_id: str | None,
    status: str,
    reasons: Sequence[str],
    integrity_failure: bool,
    pins: Mapping[str, Any],
    population: Mapping[str, Any],
    arms: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    comparisons: Mapping[str, Any],
    thresholds: Mapping[str, Any],
    integrity: Mapping[str, Any],
) -> DecisionReport:
    exit_code = {"PASS": 0, "HOLD": 2, "FAIL": 3}[status]
    if status == "PASS":
        allowed = (*NON_PREDICTIVE_USES, PREDICTION_USE)
        blocked: tuple[str, ...] = ()
    elif status == "FAIL" and integrity_failure:
        allowed = ()
        blocked = (*NON_PREDICTIVE_USES, PREDICTION_USE)
    else:
        allowed = NON_PREDICTIVE_USES
        blocked = (PREDICTION_USE,)
    report = DecisionReport(
        schema_version=SCHEMA_VERSION,
        experiment_id=experiment_id,
        status=status,
        exit_code=exit_code,
        claim_allowed=status == "PASS",
        reasons=tuple(dict.fromkeys(reasons)),
        allowed_use=tuple(allowed),
        blocked_use=tuple(blocked),
        pins=dict(pins),
        population=dict(population),
        arms=dict(arms),
        cases=tuple(cases),
        comparisons=dict(comparisons),
        thresholds=dict(thresholds),
        integrity=dict(integrity),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _load_thresholds(root: Path) -> dict[str, Any]:
    path = root / "configs" / "persona-backtest" / "gates.yaml"
    if not path.is_file():
        path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "persona-backtest"
            / "gates.yaml"
        )
    payload, _ = load_gate_policy(path)
    return payload


def _load_lock(root: Path, reasons: list[str]) -> dict[str, Any]:
    path = root / "configs" / "persona-backtest" / "lock.json"
    if not path.is_file():
        path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "persona-backtest"
            / "lock.json"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        reasons.append("missing or malformed persona-backtest lock")
        return {}
    if not isinstance(payload, dict):
        reasons.append("malformed persona-backtest lock")
        return {}
    return payload


def _read_mapping(path: Path, name: str, reasons: list[str]) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        reasons.append(f"missing or malformed {name}: {path}")
        return {}
    if not isinstance(payload, dict):
        reasons.append(f"malformed {name}: {path}")
        return {}
    return payload


def _read_bytes(path: Path, name: str, reasons: list[str]) -> bytes | None:
    try:
        return path.expanduser().resolve().read_bytes()
    except OSError:
        reasons.append(f"unable to read {name}: {path}")
        return None


def _manifest_path(value: Any, root: Path, name: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{name} must be a nonempty repo-relative path")
    resolved = (root / value).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} escapes repo_root") from exc
    return resolved


def _resolve_inside(path: Path, root: Path, name: str) -> Path:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} must be inside repo_root") from exc
    return resolved


def _resolve_report(path: Path, root: Path) -> Path:
    return _resolve_inside(path, root, "report_path")


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("report cannot contain non-finite numbers")
    return value


__all__ = ["DecisionReport", "ParsedDecision", "parse_decision", "score_run"]
