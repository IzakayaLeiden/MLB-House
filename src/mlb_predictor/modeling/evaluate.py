"""Holdout metrics and explicit release gates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .artifact import ArtifactError

EPSILON = 1e-15
RELATIVE_GATE = 0.99
REPRODUCIBILITY_TOLERANCE = 1e-6
PARITY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Evaluation:
    game_pks: tuple[int, ...]
    labels: tuple[int, ...]
    probabilities: tuple[float, ...]
    baseline_probability: float
    model_log_loss: float
    baseline_log_loss: float


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    reason: str | None


def clipped_probability(value: float, *, epsilon: float = EPSILON) -> float:
    if not math.isfinite(value) or not 0.0 < epsilon < 0.5:
        raise ArtifactError("invalid probability or epsilon")
    return min(1.0 - epsilon, max(epsilon, value))


def binary_log_loss(
    labels: Sequence[int], probabilities: Sequence[float], *, epsilon: float = EPSILON
) -> float:
    if len(labels) == 0 or len(labels) != len(probabilities):
        raise ArtifactError("metric labels and probabilities must be nonempty and equal length")
    total = 0.0
    for label, probability in zip(labels, probabilities, strict=True):
        if label not in (0, 1):
            raise ArtifactError("labels must be binary")
        clipped = clipped_probability(float(probability), epsilon=epsilon)
        total -= label * math.log(clipped) + (1 - label) * math.log1p(-clipped)
    return total / len(labels)


def evaluate(
    game_pks: Sequence[int],
    labels: Sequence[int],
    probabilities: Sequence[float],
    baseline_probability: float,
) -> Evaluation:
    if len(game_pks) == 0 or len(game_pks) != len(labels) or len(labels) != len(probabilities):
        raise ArtifactError(
            "evaluation game_pks, labels, and probabilities must be nonempty and equal length"
        )
    if len(game_pks) != len(set(game_pks)) or tuple(game_pks) != tuple(sorted(game_pks)):
        raise ArtifactError("evaluation gamePks must be unique and sorted")
    model_loss = binary_log_loss(labels, probabilities)
    baseline_loss = binary_log_loss(labels, [baseline_probability] * len(labels))
    return Evaluation(
        tuple(game_pks),
        tuple(labels),
        tuple(float(p) for p in probabilities),
        float(baseline_probability),
        model_loss,
        baseline_loss,
    )


def performance_gate(evaluation: Evaluation) -> GateResult:
    if evaluation.model_log_loss <= evaluation.baseline_log_loss * RELATIVE_GATE:
        return GateResult(True, None)
    return GateResult(False, "HOLDOUT_PERFORMANCE_FAILED")


def reproducibility_gate(
    first: Evaluation,
    second: Evaluation,
    *,
    first_model_sha256: str,
    second_model_sha256: str,
) -> GateResult:
    if not first.game_pks or not first.probabilities or not second.probabilities:
        return GateResult(False, "HOLDOUT_REPRODUCIBILITY_EMPTY")
    if (
        first.game_pks != second.game_pks
        or first.labels != second.labels
        or len(first.probabilities) != len(second.probabilities)
    ):
        return GateResult(False, "HOLDOUT_REPRODUCIBILITY_ROWSET_MISMATCH")
    if not first_model_sha256 or not second_model_sha256:
        return GateResult(False, "HOLDOUT_REPRODUCIBILITY_MODEL_IDENTITY_MISSING")
    if not _is_sha256(first_model_sha256) or not _is_sha256(second_model_sha256):
        return GateResult(False, "HOLDOUT_REPRODUCIBILITY_MODEL_IDENTITY_INVALID")
    if first_model_sha256 != second_model_sha256:
        return GateResult(False, "HOLDOUT_REPRODUCIBILITY_MODEL_MISMATCH")
    if (
        any(
            abs(left - right) > REPRODUCIBILITY_TOLERANCE
            for left, right in zip(first.probabilities, second.probabilities, strict=True)
        )
        or abs(first.model_log_loss - second.model_log_loss) > REPRODUCIBILITY_TOLERANCE
    ):
        return GateResult(False, "HOLDOUT_REPRODUCIBILITY_FAILED")
    return GateResult(True, None)


def parity_gate(reference: Sequence[float], runtime: Sequence[float]) -> GateResult:
    if len(reference) == 0 or len(runtime) == 0:
        return GateResult(False, "MODEL_PARITY_EMPTY")
    if len(reference) != len(runtime):
        return GateResult(False, "MODEL_PARITY_LENGTH_MISMATCH")
    try:
        difference = max(abs(float(a) - float(b)) for a, b in zip(reference, runtime, strict=True))
    except (TypeError, ValueError):
        return GateResult(False, "MODEL_PARITY_INVALID")
    if not math.isfinite(difference) or difference > PARITY_TOLERANCE:
        return GateResult(False, "MODEL_PARITY_FAILED")
    return GateResult(True, None)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
