"""Deterministic, dependency-free metrics for persona backtests."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
from numbers import Real
from typing import TypeAlias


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


Choice: TypeAlias = Hashable
ChoiceRows: TypeAlias = Mapping[Hashable, Sequence[Choice]] | Sequence[Sequence[Choice]]


def entropy(probabilities: Sequence[float]) -> EntropyResult:
    """Return natural-log Shannon entropy and entropy normalized to ``[0, 1]``."""

    values = _probability_vector("probabilities", probabilities)
    raw = -math.fsum(value * math.log(value) for value in values if value > 0.0)
    raw = _positive_zero(raw)
    normalized = raw / math.log(len(values)) if len(values) > 1 else 0.0
    return EntropyResult(value=raw, normalized=_positive_zero(normalized))


def icc_one_hot(case_choices: ChoiceRows) -> float:
    """Compute one-way random-effects ICC(1,1) over case-option groups.

    ``case_choices`` may contain raw categorical choices grouped by case, or an
    explicit ``case × response × option`` one-hot matrix. Raw option identifiers
    are used only for equality, so renaming or reordering them cannot affect the
    result.
    """

    is_mapping = isinstance(case_choices, Mapping)
    rows = _materialize_case_rows(case_choices)
    groups = (
        _explicit_one_hot_groups([rows])
        if not is_mapping and _is_one_hot_response_matrix(rows)
        else _one_hot_groups(rows)
    )
    group_count = len(groups)
    group_sizes = [len(group) for group in groups]
    observation_count = sum(group_sizes)

    grand_mean = math.fsum(math.fsum(group) for group in groups) / observation_count
    total_ss = math.fsum(
        (observation - grand_mean) ** 2 for group in groups for observation in group
    )
    # A single observed category produces an all-one matrix. There is no
    # estimable variance, but this is the strongest possible response collapse.
    if math.isclose(total_ss, 0.0, rel_tol=0.0, abs_tol=1e-15):
        return 1.0
    if group_count < 2 or observation_count <= group_count:
        raise ValueError(
            "ICC requires at least two groups with residual degrees of freedom"
        )

    means = [math.fsum(group) / len(group) for group in groups]
    ss_between = math.fsum(
        size * (mean - grand_mean) ** 2
        for size, mean in zip(group_sizes, means, strict=True)
    )
    ss_within = math.fsum(
        (observation - mean) ** 2
        for group, mean in zip(groups, means, strict=True)
        for observation in group
    )
    ms_between = ss_between / (group_count - 1)
    ms_within = ss_within / (observation_count - group_count)
    n0 = (
        observation_count
        - math.fsum(size * size for size in group_sizes) / observation_count
    ) / (group_count - 1)
    denominator = ms_between + (n0 - 1.0) * ms_within
    if math.isclose(denominator, 0.0, rel_tol=0.0, abs_tol=1e-15):
        return 1.0

    result = (ms_between - ms_within) / denominator
    # Round-off can exceed the theoretical upper bound by a few ulps.
    return min(1.0, max(-1.0, _positive_zero(result)))


def effective_sample_size(n: int, icc: float) -> float:
    """Apply the ICC design effect, treating non-positive ICC as no dependence."""

    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    coefficient = _finite_number("icc", icc)
    if coefficient < -1.0 or coefficient > 1.0:
        raise ValueError("icc must be between -1 and 1")
    rho = max(0.0, coefficient)
    return n / (1.0 + (n - 1) * rho)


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


def _materialize_case_rows(case_choices: ChoiceRows) -> list[list[Choice]]:
    source = (
        case_choices.values() if isinstance(case_choices, Mapping) else case_choices
    )
    if isinstance(source, (str, bytes)):
        raise ValueError("case_choices must contain response sequences")
    try:
        rows = [list(row) for row in source]
    except TypeError as error:
        raise ValueError("case_choices must contain response sequences") from error
    if not rows or any(not row for row in rows):
        raise ValueError("case_choices and every case must contain responses")
    return rows


def _one_hot_groups(rows: list[list[Choice]]) -> list[list[float]]:
    first = rows[0][0]
    if _looks_like_vector(first):
        return _explicit_one_hot_groups(rows)

    options: dict[Choice, None] = {}
    for row in rows:
        for choice in row:
            try:
                options.setdefault(choice, None)
            except TypeError as error:
                raise ValueError("categorical choices must be hashable") from error
    return [
        [1.0 if choice == option else 0.0 for choice in row]
        for row in rows
        for option in options
    ]


def _looks_like_vector(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _is_one_hot_response_matrix(rows: list[list[Choice]]) -> bool:
    option_count = len(rows[0])
    if option_count == 0 or any(len(row) != option_count for row in rows):
        return False
    try:
        vectors = [
            tuple(_finite_number("one-hot vector", value) for value in row)
            for row in rows
        ]
    except ValueError:
        return False
    return all(
        all(value in (0.0, 1.0) for value in vector) and sum(vector) == 1.0
        for vector in vectors
    )


def _explicit_one_hot_groups(rows: list[list[Choice]]) -> list[list[float]]:
    first = rows[0][0]
    assert isinstance(first, Sequence)
    option_count = len(first)
    if option_count == 0:
        raise ValueError("one-hot vectors must not be empty")

    matrix: list[list[tuple[float, ...]]] = []
    for row in rows:
        matrix_row: list[tuple[float, ...]] = []
        for observation in row:
            if not _looks_like_vector(observation) or len(observation) != option_count:
                raise ValueError("one-hot vectors must have a consistent size")
            vector = tuple(
                _finite_number("one-hot vector", value) for value in observation
            )
            if any(value not in (0.0, 1.0) for value in vector) or sum(vector) != 1.0:
                raise ValueError("each response must be a valid one-hot vector")
            matrix_row.append(vector)
        matrix.append(matrix_row)

    return [
        [observation[option_index] for observation in row]
        for row in matrix
        for option_index in range(option_count)
    ]


def _positive_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


__all__ = [
    "BootstrapInterval",
    "EntropyResult",
    "brier",
    "effective_sample_size",
    "entropy",
    "icc_one_hot",
    "log_loss",
    "paired_bootstrap",
]
