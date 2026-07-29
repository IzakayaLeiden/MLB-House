"""Numerically stable binary probability and log-loss helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

EPSILON = 1e-15


def clip_probability(probability: float, *, epsilon: float = EPSILON) -> float:
    """Clip a finite binary probability to the sealed closed interval."""
    if not math.isfinite(probability):
        raise ValueError("probability must be finite")
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be between zero and one half")
    return min(max(float(probability), epsilon), 1.0 - epsilon)


def home_away_probabilities(
    home_win_probability: float, *, epsilon: float = EPSILON
) -> tuple[float, float]:
    """Return clipped away/home probabilities derived from one home probability."""
    home = clip_probability(home_win_probability, epsilon=epsilon)
    away = 1.0 - home
    if abs((away + home) - 1.0) > 1e-12:
        raise AssertionError("binary probabilities do not sum to one")
    return away, home


def binary_log_loss(
    labels: Sequence[int | bool] | Iterable[int | bool],
    home_win_probabilities: Sequence[float] | Iterable[float],
    *,
    epsilon: float = EPSILON,
) -> float:
    """Calculate game-weighted clipped binary log loss for home-win labels."""
    ys = tuple(labels)
    probabilities = tuple(home_win_probabilities)
    if not ys:
        raise ValueError("at least one label is required")
    if len(ys) != len(probabilities):
        raise ValueError("labels and probabilities must have equal lengths")

    total = 0.0
    for label, probability in zip(ys, probabilities, strict=True):
        if label not in (0, 1, False, True):
            raise ValueError("binary log loss labels must be zero or one")
        home = clip_probability(float(probability), epsilon=epsilon)
        total -= math.log(home) if bool(label) else math.log1p(-home)
    return total / len(ys)


def meets_relative_improvement(
    model_loss: float,
    baseline_loss: float,
    *,
    required_ratio: float = 0.99,
) -> bool:
    """Return whether model loss meets the sealed relative baseline threshold."""
    if not math.isfinite(model_loss) or not math.isfinite(baseline_loss):
        raise ValueError("losses must be finite")
    if not 0.0 < required_ratio <= 1.0:
        raise ValueError("required ratio must be in (0, 1]")
    return model_loss <= baseline_loss * required_ratio
