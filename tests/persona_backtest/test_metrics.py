from __future__ import annotations

import math

import pytest

from tools.persona_backtest.metrics import (
    brier,
    effective_sample_size,
    entropy,
    icc_one_hot,
    log_loss,
    paired_bootstrap,
)


def test_entropy_and_effective_sample_size_detect_collapse() -> None:
    result = entropy([1.0, 0.0])

    assert result.value == 0.0
    assert result.normalized == 0.0
    assert effective_sample_size(200, 1.0) == 1.0
    assert effective_sample_size(200, -0.2) == 200.0


def test_entropy_normalizes_a_uniform_distribution() -> None:
    result = entropy([0.25, 0.25, 0.25, 0.25])

    assert result.value == pytest.approx(math.log(4.0))
    assert result.normalized == pytest.approx(1.0)


def test_losses_reward_the_known_distribution() -> None:
    assert brier([0.75, 0.25], [0.75, 0.25]) == 0.0
    assert brier([0.25, 0.75], [0.75, 0.25]) == 0.5
    assert log_loss([0.75, 0.25], [0.75, 0.25]) < log_loss([0.25, 0.75], [0.75, 0.25])


def test_identical_two_hundred_choices_have_unit_icc_and_ess() -> None:
    choices = {"case-a": ["adopt"] * 200}

    rho = icc_one_hot(choices)

    assert rho == 1.0
    assert effective_sample_size(200, rho) == 1.0


def test_identical_one_hot_responses_with_zero_within_variance_have_unit_icc() -> None:
    matrix = [
        [[1, 0]] * 100,
        [[0, 1]] * 100,
    ]

    assert icc_one_hot(matrix) == 1.0


def test_single_case_one_hot_matrix_detects_collapse_and_balance() -> None:
    collapsed = [[1, 0]] * 200
    balanced = [[1, 0], [0, 1]] * 100

    assert icc_one_hot(collapsed) == 1.0
    assert icc_one_hot(balanced) <= 0.0


def test_balanced_choices_have_non_positive_icc_and_full_ess() -> None:
    balanced = ["adopt", "decline"] * 100
    choices = {
        "case-a": balanced,
        "case-b": list(reversed(balanced)),
    }

    rho = icc_one_hot(choices)

    assert rho <= 0.0
    assert effective_sample_size(200, rho) == 200.0


def test_icc_is_invariant_to_option_identifiers() -> None:
    original = {
        "case-a": ["adopt"] * 8 + ["decline"] * 2,
        "case-b": ["adopt"] * 3 + ["decline"] * 7,
    }
    renamed = {
        "case-a": [987] * 8 + [-43] * 2,
        "case-b": [987] * 3 + [-43] * 7,
    }

    assert icc_one_hot(original) == pytest.approx(icc_one_hot(renamed))


def test_bootstrap_is_paired_deterministic_and_order_insensitive() -> None:
    improvements = [0.2, 0.4, 0.1, 0.3]

    first = paired_bootstrap(improvements, 10_000, 0.95, 20_260_813)
    second = paired_bootstrap(improvements, 10_000, 0.95, 20_260_813)
    permuted = paired_bootstrap([0.3, 0.1, 0.4, 0.2], 10_000, 0.95, 20_260_813)

    assert first == second == permuted
    assert first.mean == pytest.approx(0.25)
    assert first.lower > 0.0
    assert first.lower <= first.mean <= first.upper


def test_bootstrap_constant_sample_has_exact_interval() -> None:
    interval = paired_bootstrap([0.25], 7, 0.80, 99)

    assert interval.mean == interval.lower == interval.upper == 0.25


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (entropy, ([],)),
        (entropy, ([0.4, 0.4],)),
        (brier, ([1.0], [0.5, 0.5])),
        (log_loss, ([1.0, 0.0], [0.5, -0.5])),
        (effective_sample_size, (0, 0.0)),
        (paired_bootstrap, ([], 10, 0.95, 1)),
    ],
)
def test_metrics_reject_malformed_inputs(function, args) -> None:
    with pytest.raises(ValueError):
        function(*args)
