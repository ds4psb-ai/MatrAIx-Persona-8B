"""Fixed predictive-v1 gate policy shared by prepare, runner, and scoring."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Final, Mapping

import yaml


EXPECTED_GATES: Final[Mapping[str, Any]] = {
    "stage_a_min_cases": 8,
    "stage_a_max_cases": 12,
    "stage_b_min_cases": 30,
    "min_valid_response_rate": 0.95,
    "min_median_normalized_entropy": 0.10,
    "min_brier_improvement": 0.02,
    "max_matched_mean_brier": 0.25,
    "max_matched_mean_calibration_error": 0.15,
    "bootstrap_resamples": 10000,
    "bootstrap_confidence": 0.95,
    "bootstrap_seed": 20260813,
}


def load_gate_policy(path: Path) -> tuple[dict[str, Any], str]:
    """Read exact bytes and reject any semantic drift from predictive-v1."""
    try:
        data = path.expanduser().resolve().read_bytes()
        payload = yaml.safe_load(data)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid persona backtest gates: {path}") from exc
    if not isinstance(payload, dict) or payload != dict(EXPECTED_GATES):
        raise ValueError("gates.yaml does not match the fixed predictive-v1 policy")
    return dict(payload), hashlib.sha256(data).hexdigest()


def validate_gate_digest(path: Path, expected_sha256: object) -> dict[str, Any]:
    """Validate both fixed semantics and the exact prepared policy bytes."""
    payload, observed = load_gate_policy(path)
    if not isinstance(expected_sha256, str) or observed != expected_sha256:
        raise ValueError("gates sha256 mismatch")
    return payload
