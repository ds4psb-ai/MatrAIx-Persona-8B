from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from tools.persona_backtest.models import (
    CaseLabels,
    CaseSpec,
    CasesSpec,
    LabelsSpec,
    load_cases,
    load_labels,
    to_jsonable,
)


FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


def test_fixture_contracts_join_on_experiment_case_and_options() -> None:
    """Catch loaders that fail to validate the complete cases-to-labels join."""
    cases = load_cases(FIXTURES / "cases.yaml")
    labels = load_labels(FIXTURES / "labels.json", cases)

    assert isinstance(cases, CasesSpec)
    assert isinstance(labels, LabelsSpec)
    assert cases.experiment_id == labels.experiment_id == "fixture-v1"
    assert [case.case_id for case in cases.cases] == ["case-a", "case-b"]
    assert all(len(case.matched_personas) == 4 for case in cases.cases)
    assert labels.cases[0].counts["adopt"] > 900_000_000
    assert all(
        path.is_absolute() for case in cases.cases for path in case.matched_personas
    )


def test_specs_are_immutable_and_serialize_to_json_safe_values() -> None:
    """Catch mutable public records or Path values leaking into JSON artifacts."""
    cases = load_cases(FIXTURES / "cases.yaml", repo_root=ROOT)

    with pytest.raises(FrozenInstanceError):
        cases.experiment_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cases.cases[0].options[0].option_id = "changed"  # type: ignore[misc]

    encoded = json.dumps(to_jsonable(cases), sort_keys=True)
    assert '"experiment_id": "fixture-v1"' in encoded
    assert str((FIXTURES / "personas" / "case-a-1.yaml").resolve()) in encoded

    labels = load_labels(FIXTURES / "labels.json", cases)
    with pytest.raises(TypeError):
        labels.cases[0].counts["adopt"] = 0  # type: ignore[index]
    label_payload = to_jsonable(labels)
    assert label_payload["cases"][0]["counts"] == dict(labels.cases[0].counts)

    directly_constructed = CaseLabels("direct", {"adopt": 1})
    with pytest.raises(TypeError):
        directly_constructed.counts["adopt"] = 0  # type: ignore[index]


def test_direct_specs_copy_mutable_collections_into_immutable_values() -> None:
    """Catch caller-owned lists or mappings mutating a constructed contract."""
    options = [load_cases(FIXTURES / "cases.yaml").cases[0].options[0]]
    personas = [FIXTURES / "personas" / "case-a-1.yaml"]
    case = CaseSpec("direct", "context", "question", options, personas)  # type: ignore[arg-type]
    options.clear()
    personas.clear()
    assert len(case.options) == 1
    assert len(case.matched_personas) == 1

    source_cases = [case, case]
    spec = CasesSpec("1.0", "direct", source_cases)  # type: ignore[arg-type]
    source_cases.clear()
    assert len(spec.cases) == 2

    source_labels = [CaseLabels("direct", {"adopt": 1})]
    label_spec = LabelsSpec("1.0", "direct", source_labels)  # type: ignore[arg-type]
    source_labels.clear()
    assert len(label_spec.cases) == 1


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda payload: payload.update({"mystery": True}), "unknown keys"),
        (
            lambda payload: payload["cases"][0].update({"outcome": "adopt"}),
            "answer-bearing",
        ),
        (
            lambda payload: payload["cases"][1].update(
                {"case_id": payload["cases"][0]["case_id"]}
            ),
            "duplicate .*case_id",
        ),
        (
            lambda payload: payload.update({"cases": payload["cases"][:1]}),
            "at least 2 cases",
        ),
        (
            lambda payload: payload["cases"][0].update(
                {"options": payload["cases"][0]["options"][:1]}
            ),
            "at least 2 options",
        ),
        (
            lambda payload: payload["cases"][0]["options"][1].update(
                {"id": payload["cases"][0]["options"][0]["id"]}
            ),
            "duplicate option id",
        ),
        (
            lambda payload: payload["cases"][0].update(
                {"matched_personas": payload["cases"][0]["matched_personas"][:3]}
            ),
            "same cohort size",
        ),
        (
            lambda payload: payload["cases"][0]["matched_personas"].__setitem__(
                1,
                "./" + payload["cases"][0]["matched_personas"][0],
            ),
            "duplicate persona path",
        ),
        (
            lambda payload: payload["cases"][0].update(
                {"matched_personas": ["/tmp/outside.yaml"] * 4}
            ),
            "inside repo_root",
        ),
        (
            lambda payload: payload["cases"][0].update(
                {
                    "matched_personas": [
                        "tests/persona_backtest/fixtures/personas/missing.yaml"
                    ]
                    * 4
                }
            ),
            "not found",
        ),
    ],
)
def test_cases_reject_invalid_contracts(tmp_path: Path, mutation, match: str) -> None:
    """Catch cases that could leak answers or make arms incomparable."""
    payload = yaml.safe_load((FIXTURES / "cases.yaml").read_text())
    mutation(payload)
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(ValueError, match=match):
        load_cases(path, repo_root=ROOT)


def test_cases_reject_normalized_duplicate_decision_content(tmp_path: Path) -> None:
    """Catch cloned historical cases whose IDs and cohorts were merely changed."""
    payload = yaml.safe_load((FIXTURES / "cases.yaml").read_text())
    first, clone = payload["cases"]
    clone["context"] = f"  {first['context'].replace('concise ', 'concise   ')}  "
    clone["question"] = f"\n{first['question']}\n"
    clone["options"] = [
        {"id": option["id"], "label": option["label"].replace(" ", "   ")}
        for option in first["options"]
    ]
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(
        ValueError,
        match="duplicate historical case content.*case-a.*case-b",
    ):
        load_cases(path, repo_root=ROOT)


def test_cases_allow_persona_reuse_across_different_decisions(tmp_path: Path) -> None:
    """Catch a global persona-uniqueness rule that would reject valid reuse."""
    payload = yaml.safe_load((FIXTURES / "cases.yaml").read_text())
    payload["cases"][1]["matched_personas"] = list(
        payload["cases"][0]["matched_personas"]
    )
    path = tmp_path / "cases.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))

    cases = load_cases(path, repo_root=ROOT)

    assert cases.cases[0].matched_personas == cases.cases[1].matched_personas


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda payload: payload.update({"mystery": True}), "unknown keys"),
        (
            lambda payload: payload.update({"experiment_id": "wrong"}),
            "experiment_id",
        ),
        (
            lambda payload: payload["cases"][1].update(
                {"case_id": payload["cases"][0]["case_id"]}
            ),
            "duplicate .*case_id",
        ),
        (lambda payload: payload.update({"cases": payload["cases"][:1]}), "coverage"),
        (
            lambda payload: payload["cases"][0]["counts"].update({"unknown": 1}),
            "unknown option",
        ),
        (
            lambda payload: payload["cases"][0].update(
                {"counts": {"adopt": 0, "decline": 0}}
            ),
            "positive total",
        ),
        (
            lambda payload: payload["cases"][0]["counts"].update({"adopt": -1}),
            "non-negative integer",
        ),
        (
            lambda payload: payload["cases"][0]["counts"].update({"adopt": True}),
            "non-negative integer",
        ),
    ],
)
def test_labels_reject_invalid_contracts(tmp_path: Path, mutation, match: str) -> None:
    """Catch labels that cannot be joined into complete observed distributions."""
    cases = load_cases(FIXTURES / "cases.yaml", repo_root=ROOT)
    payload = json.loads((FIXTURES / "labels.json").read_text())
    mutation(payload)
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=match):
        load_labels(path, cases)
