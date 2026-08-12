"""Survey prompt assembly at the Harbor Task boundary."""

from pathlib import Path

from harbor.models.task.task import Task


def _write_survey_task(task_dir: Path) -> None:
    task_dir.mkdir(parents=True)
    (task_dir / "environment").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n")
    (task_dir / "tests").mkdir()
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    (task_dir / "input").mkdir()
    (task_dir / "input" / "context.md").write_text("A known historical case.\n")
    (task_dir / "input" / "questionnaire.yaml").write_text(
        """schemaVersion: "1.0"
id: blind_decision
title: Blind decision
questions:
  - id: decision
    prompt: Which action would you take?
    type: single_choice
    required: true
    options:
      - id: adopt
        label: Adopt the product
      - id: decline
        label: Decline the product
"""
    )
    (task_dir.parent / "sealed-labels.json").write_text(
        '{"decision": "SEALED_HOLDOUT_LABEL"}\n'
    )
    (task_dir / "instruction.md").write_text(
        "Read the context and answer every required question.\n"
    )
    (task_dir / "task.toml").write_text(
        """version = "1.0"
artifacts = ["/app/output"]

[metadata]
type = "survey"

[environment]
"""
    )


def test_survey_task_prompt_exposes_questionnaire_and_cli_submission_contract(
    tmp_path: Path,
) -> None:
    """Catch CLI trials receiving prose without the form or writable envelope."""
    task_dir = tmp_path / "survey-task"
    _write_survey_task(task_dir)

    instruction = Task(task_dir).instruction

    assert "Which action would you take?" in instruction
    assert "decision" in instruction
    assert "adopt" in instruction
    assert "decline" in instruction
    assert "/app/output/survey_result.json" in instruction
    assert "mkdir -p /app/output" in instruction
    assert '"answers"' in instruction
    assert '"trajectory"' in instruction
    assert '"timestamp"' in instruction
    assert '"actor"' in instruction
    assert '"action"' in instruction
    assert '"context"' in instruction
    assert '"outcome"' in instruction
    assert "ask_question" in instruction
    assert "SEALED_HOLDOUT_LABEL" not in instruction
