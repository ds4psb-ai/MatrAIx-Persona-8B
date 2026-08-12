"""Deterministic, dependency-free metrics for persona backtests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from numbers import Real


@dataclass(frozen=True)
class EntropyResult:
    """Shannon entropy and its normalization by the declared category count."""

    value: float
    normalized: float

    @property
    def raw(self) -> float:
        """Alias that makes serialized-call-site intent explicit."""

        return self.value


@dataclass(frozen=True)
class BootstrapInterval:
    """Mean paired improvement and its percentile bootstrap interval."""

    mean: float
    lower: float
    upper: float

    @property
    def estimate(self) -> float:
        """Conventional alias for the point estimate."""

        return self.mean


def entropy(probabilities: Sequence[float]) -> EntropyResult:
    """Return natural-log Shannon entropy and entropy normalized to ``[0, 1]``."""

    values = _probability_vector("probabilities", probabilities)
    raw = -math.fsum(value * math.log(value) for value in values if value > 0.0)
    raw = _positive_zero(raw)
    normalized = raw / math.log(len(values)) if len(values) > 1 else 0.0
    return EntropyResult(value=raw, normalized=_positive_zero(normalized))


def effective_choice_count(entropy_value: float) -> float:
    """Return Hill number exp(H), an honest count of occupied choice diversity."""

    value = _finite_number("entropy", entropy_value)
    if value < 0.0:
        raise ValueError("entropy must be non-negative")
    return math.exp(value)


def brier(predicted: Sequence[float], target: Sequence[float]) -> float:
    """Return the unscaled multiclass Brier score."""

    predicted_values, target_values = _distribution_pair(predicted, target)
    return math.fsum(
        (prediction - truth) ** 2
        for prediction, truth in zip(predicted_values, target_values, strict=True)
    )


def log_loss(predicted: Sequence[float], target: Sequence[float]) -> float:
    """Return categorical cross-entropy with clipping only inside ``log``."""

    predicted_values, target_values = _distribution_pair(predicted, target)
    return -math.fsum(
        truth * math.log(max(prediction, 1e-15))
        for prediction, truth in zip(predicted_values, target_values, strict=True)
        if truth > 0.0
    )


def paired_bootstrap(
    improvements: Sequence[float],
    resamples: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Bootstrap the paired case-level mean with deterministic percentile bounds."""

    values = sorted(_finite_number("improvement", value) for value in improvements)
    if not values:
        raise ValueError("improvements must not be empty")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples <= 0:
        raise ValueError("resamples must be a positive integer")
    confidence_value = _finite_number("confidence", confidence)
    if not 0.0 < confidence_value < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    rng = random.Random(seed)
    case_count = len(values)
    sample_means = sorted(
        math.fsum(values[rng.randrange(case_count)] for _ in range(case_count))
        / case_count
        for _ in range(resamples)
    )
    tail = (1.0 - confidence_value) / 2.0
    lower_index = math.floor(tail * (resamples - 1))
    upper_index = math.ceil((1.0 - tail) * (resamples - 1))
    return BootstrapInterval(
        mean=math.fsum(values) / case_count,
        lower=sample_means[lower_index],
        upper=sample_means[upper_index],
    )


def _probability_vector(name: str, values: Sequence[float]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of probabilities")
    result = tuple(_finite_number(name, value) for value in values)
    if not result:
        raise ValueError(f"{name} must not be empty")
    if any(value < 0.0 or value > 1.0 for value in result):
        raise ValueError(f"{name} values must be between 0 and 1")
    if not math.isclose(math.fsum(result), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{name} must sum to 1")
    return result


def _distribution_pair(
    predicted: Sequence[float], target: Sequence[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    predicted_values = _probability_vector("predicted", predicted)
    target_values = _probability_vector("target", target)
    if len(predicted_values) != len(target_values):
        raise ValueError("predicted and target must have the same number of options")
    return predicted_values, target_values


def _finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain only real numbers")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must contain only finite numbers")
    return result


def _positive_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


__all__ = [
    "BootstrapInterval",
    "EntropyResult",
    "brier",
    "entropy",
    "effective_choice_count",
    "log_loss",
    "paired_bootstrap",
]
