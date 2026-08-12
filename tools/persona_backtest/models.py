"""Strict, immutable input contracts for blind persona backtests."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
from unicodedata import normalize

import yaml


SCHEMA_VERSION = "1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
ANSWER_BEARING_CASE_KEYS = frozenset(
    {"label", "labels", "outcome", "outcomes", "actual", "ground_truth"}
)


@dataclass(frozen=True, slots=True)
class OptionSpec:
    option_id: str
    label: str


@dataclass(frozen=True, slots=True)
class CaseSpec:
    case_id: str
    context: str
    question: str
    options: tuple[OptionSpec, ...]
    matched_personas: tuple[Path, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", tuple(self.options))
        object.__setattr__(self, "matched_personas", tuple(self.matched_personas))


@dataclass(frozen=True, slots=True)
class CasesSpec:
    schema_version: str
    experiment_id: str
    cases: tuple[CaseSpec, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "cases", tuple(self.cases))


@dataclass(frozen=True, slots=True)
class CaseLabels:
    case_id: str
    counts: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", MappingProxyType(dict(self.counts)))


@dataclass(frozen=True, slots=True)
class LabelsSpec:
    schema_version: str
    experiment_id: str
    cases: tuple[CaseLabels, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "cases", tuple(self.cases))


def load_cases(path: Path, *, repo_root: Path | None = None) -> CasesSpec:
    """Load label-free cases and validate every persona through MatrAIx."""
    source = path.expanduser().resolve()
    root = (repo_root or REPO_ROOT).expanduser().resolve()
    payload = _load_yaml_mapping(source, "cases")
    _require_keys(payload, {"schema_version", "experiment_id", "cases"}, "cases")

    schema_version = _required_text(payload["schema_version"], "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    experiment_id = _required_text(payload["experiment_id"], "experiment_id")
    raw_cases = _list(payload["cases"], "cases")
    if len(raw_cases) < 2:
        raise ValueError("cases must contain at least 2 cases")

    cases = tuple(_parse_case(raw, root, index) for index, raw in enumerate(raw_cases))
    case_ids = [case.case_id for case in cases]
    _reject_duplicates(case_ids, "case_id")
    _reject_duplicate_case_content(cases)
    cohort_sizes = {len(case.matched_personas) for case in cases}
    if len(cohort_sizes) != 1:
        raise ValueError("every case must have the same cohort size")

    return CasesSpec(schema_version, experiment_id, cases)


def load_labels(path: Path, cases: CasesSpec) -> LabelsSpec:
    """Load aggregate labels and require an exact case/option join."""
    source = path.expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid labels JSON: {source}") from exc
    payload = _mapping(payload, "labels")
    _require_keys(payload, {"schema_version", "experiment_id", "cases"}, "labels")

    schema_version = _required_text(payload["schema_version"], "schema_version")
    if schema_version != cases.schema_version:
        raise ValueError("labels schema_version does not match cases")
    experiment_id = _required_text(payload["experiment_id"], "experiment_id")
    if experiment_id != cases.experiment_id:
        raise ValueError("labels experiment_id does not match cases")

    raw_labels = _list(payload["cases"], "labels.cases")
    parsed = tuple(
        _parse_case_labels(raw, index) for index, raw in enumerate(raw_labels)
    )
    label_ids = [item.case_id for item in parsed]
    _reject_duplicates(label_ids, "label case_id")

    expected_ids = {case.case_id for case in cases.cases}
    observed_ids = set(label_ids)
    if observed_ids != expected_ids:
        missing = sorted(expected_ids - observed_ids)
        extra = sorted(observed_ids - expected_ids)
        raise ValueError(
            f"label case coverage mismatch: missing={missing}, extra={extra}"
        )

    case_by_id = {case.case_id: case for case in cases.cases}
    for item in parsed:
        expected_options = {
            option.option_id for option in case_by_id[item.case_id].options
        }
        observed_options = set(item.counts)
        unknown = sorted(observed_options - expected_options)
        if unknown:
            raise ValueError(
                f"labels for {item.case_id!r} contain unknown option(s): {unknown}"
            )
        missing = sorted(expected_options - observed_options)
        if missing:
            raise ValueError(f"labels for {item.case_id!r} omit option(s): {missing}")

    return LabelsSpec(schema_version, experiment_id, parsed)


def to_jsonable(value: Any) -> Any:
    """Recursively convert contract values into deterministic JSON-safe values."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value is not JSON-safe: {type(value).__name__}")


def _parse_case(raw: Any, repo_root: Path, index: int) -> CaseSpec:
    item = _mapping(raw, f"cases[{index}]")
    answer_keys = sorted(set(item) & ANSWER_BEARING_CASE_KEYS)
    if answer_keys:
        raise ValueError(
            f"cases[{index}] contains answer-bearing key(s): {answer_keys}"
        )
    _require_keys(
        item,
        {"case_id", "context", "question", "options", "matched_personas"},
        f"cases[{index}]",
    )

    case_id = _required_text(item["case_id"], f"cases[{index}].case_id")
    context = _required_text(item["context"], f"cases[{index}].context")
    question = _required_text(item["question"], f"cases[{index}].question")
    raw_options = _list(item["options"], f"cases[{index}].options")
    if len(raw_options) < 2:
        raise ValueError(f"case {case_id!r} must contain at least 2 options")
    options = tuple(
        _parse_option(raw_option, case_id, i)
        for i, raw_option in enumerate(raw_options)
    )
    _reject_duplicates(
        [option.option_id for option in options], f"option id in {case_id!r}"
    )

    raw_personas = _list(item["matched_personas"], f"cases[{index}].matched_personas")
    if not raw_personas:
        raise ValueError(f"case {case_id!r} must contain a nonempty persona cohort")
    personas = tuple(
        _resolve_persona(value, repo_root, case_id) for value in raw_personas
    )
    _reject_duplicates([str(path) for path in personas], f"persona path in {case_id!r}")
    return CaseSpec(case_id, context, question, options, personas)


def _parse_option(raw: Any, case_id: str, index: int) -> OptionSpec:
    item = _mapping(raw, f"option {index} in {case_id!r}")
    _require_keys(item, {"id", "label"}, f"option {index} in {case_id!r}")
    return OptionSpec(
        _required_text(item["id"], f"option {index} id in {case_id!r}"),
        _required_text(item["label"], f"option {index} label in {case_id!r}"),
    )


def _parse_case_labels(raw: Any, index: int) -> CaseLabels:
    item = _mapping(raw, f"labels.cases[{index}]")
    _require_keys(item, {"case_id", "counts"}, f"labels.cases[{index}]")
    case_id = _required_text(item["case_id"], f"labels.cases[{index}].case_id")
    raw_counts = _mapping(item["counts"], f"labels for {case_id!r}")
    if not raw_counts:
        raise ValueError(f"labels for {case_id!r} must contain counts")
    counts: dict[str, int] = {}
    for key, value in raw_counts.items():
        option_id = _required_text(key, f"label option in {case_id!r}")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"label count for {case_id!r}/{option_id!r} must be a non-negative integer"
            )
        counts[option_id] = value
    if sum(counts.values()) <= 0:
        raise ValueError(f"labels for {case_id!r} must have a positive total")
    return CaseLabels(case_id, counts)


def _resolve_persona(value: Any, repo_root: Path, case_id: str) -> Path:
    text = _required_text(value, f"persona path in {case_id!r}")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(
            f"persona path for {case_id!r} must be inside repo_root: {text}"
        ) from exc
    if not resolved.is_file():
        raise ValueError(f"persona file not found for {case_id!r}: {text}")

    from matraix.agents.persona.loader import load_persona

    try:
        load_persona(resolved)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid persona YAML for {case_id!r}: {text}") from exc
    return resolved


def _load_yaml_mapping(path: Path, name: str) -> Mapping[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid {name} YAML: {path}") from exc
    return _mapping(raw, name)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} keys must be strings")
    return value


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _require_keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    observed = set(value)
    unknown = sorted(observed - expected)
    missing = sorted(expected - observed)
    if unknown:
        raise ValueError(f"{name} contains unknown keys: {unknown}")
    if missing:
        raise ValueError(f"{name} is missing required keys: {missing}")


def _reject_duplicates(values: list[str], name: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {name}: {value!r}")
        seen.add(value)


def _reject_duplicate_case_content(cases: tuple[CaseSpec, ...]) -> None:
    seen: dict[tuple[str, str, tuple[tuple[str, str], ...]], str] = {}
    for case in cases:
        content = (
            _normalize_identity_text(case.context),
            _normalize_identity_text(case.question),
            tuple(
                (
                    _normalize_identity_text(option.option_id),
                    _normalize_identity_text(option.label),
                )
                for option in case.options
            ),
        )
        first_case_id = seen.get(content)
        if first_case_id is not None:
            raise ValueError(
                "duplicate historical case content: "
                f"{first_case_id!r} and {case.case_id!r}"
            )
        seen[content] = case.case_id


def _normalize_identity_text(value: str) -> str:
    return " ".join(normalize("NFKC", value).split())
