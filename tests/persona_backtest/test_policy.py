from __future__ import annotations

from pathlib import Path

import pytest

from tools.persona_backtest.policy import EXPECTED_GATES, load_gate_policy


def test_gate_policy_rejects_relaxed_defaults(tmp_path: Path) -> None:
    """Catch preparing a run under a locally relaxed prediction policy."""
    path = tmp_path / "gates.yaml"
    relaxed = dict(EXPECTED_GATES)
    relaxed["max_matched_mean_calibration_error"] = 1.0
    path.write_text(
        "\n".join(f"{key}: {value}" for key, value in relaxed.items()) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fixed predictive-v1 policy"):
        load_gate_policy(path)
