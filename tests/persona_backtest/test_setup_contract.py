from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_lab_lock_and_setup_plan_are_pinned() -> None:
    """Catch an unpinned runtime, dataset alias, or incomplete local install."""
    lock = json.loads((ROOT / "configs/persona-backtest/lock.json").read_text())
    assert lock == {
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

    script = ROOT / "scripts/setup_persona_lab.sh"
    result = subprocess.run(
        ["bash", str(script), "--print-plan"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = result.stdout
    for required in (
        "uv venv --python 3.12",
        "uv pip install --python .venv/bin/python -e .",
        "-e packages/playground",
        "-e packages/harbor-langsmith",
        "-e packages/rewardkit",
        "MatrAIx2026/MatrAIx_Persona_1M",
        "--revision 74f1edf9c9d024e6d3e412c3fda0efccfb2029c7",
        "uv run --no-sync python",
        "bash scripts/smoke_codex_oauth.sh",
    ):
        assert required in plan
    assert "MatrAIx_Persona_1M_Public_Release" not in plan
    assert os.access(script, os.X_OK)


def test_generated_and_sealed_lab_state_is_ignored() -> None:
    """Catch accidental tracking of the local graph, runs, or sealed labels."""
    ignored = subprocess.run(
        [
            "git",
            "check-ignore",
            "graphify-out/probe",
            "persona-backtest-runs/probe",
            "sealed-labels/probe",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert ignored == [
        "graphify-out/probe",
        "persona-backtest-runs/probe",
        "sealed-labels/probe",
    ]
