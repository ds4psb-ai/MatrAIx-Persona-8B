from __future__ import annotations

import math

import pytest

from tools.persona_backtest.metrics import (
    brier,
    entropy,
    effective_choice_count,
    log_loss,
    paired_bootstrap,
)


def test_entropy_and_effective_choice_count_detect_concentration() -> None:
    result = entropy([1.0, 0.0])

    assert result.value == 0.0
    assert result.normalized == 0.0
    assert effective_choice_count(result.value) == 1.0


def test_entropy_normalizes_a_uniform_distribution() -> None:
    result = entropy([0.25, 0.25, 0.25, 0.25])

    assert result.value == pytest.approx(math.log(4.0))
    assert result.normalized == pytest.approx(1.0)
    assert effective_choice_count(result.value) == pytest.approx(4.0)


def test_losses_reward_the_known_distribution() -> None:
    assert brier([0.75, 0.25], [0.75, 0.25]) == 0.0
    assert brier([0.25, 0.75], [0.75, 0.25]) == 0.5
    assert log_loss([0.75, 0.25], [0.75, 0.25]) < log_loss([0.25, 0.75], [0.75, 0.25])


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
        (effective_choice_count, (-0.1,)),
        (paired_bootstrap, ([], 10, 0.95, 1)),
    ],
)
def test_metrics_reject_malformed_inputs(function, args) -> None:
    with pytest.raises(ValueError):
        function(*args)
