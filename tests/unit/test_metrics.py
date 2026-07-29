from __future__ import annotations

import math

import pytest

from mlb_predictor.modeling.metrics import (
    EPSILON,
    binary_log_loss,
    clip_probability,
    home_away_probabilities,
    meets_relative_improvement,
)


def test_binary_log_loss_matches_game_weighted_cross_entropy() -> None:
    loss = binary_log_loss((1, 0), (0.8, 0.1))

    assert loss == pytest.approx(-(math.log(0.8) + math.log(0.9)) / 2)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.0, EPSILON), (1.0, 1.0 - EPSILON), (-100.0, EPSILON), (100.0, 1.0 - EPSILON)],
)
def test_probability_boundaries_are_clipped_to_the_closed_runtime_interval(
    raw: float, expected: float
) -> None:
    away, home = home_away_probabilities(raw)

    assert home == expected
    assert away == 1.0 - expected
    assert away + home == pytest.approx(1.0, abs=1e-12)
    assert EPSILON <= clip_probability(raw) <= 1.0 - EPSILON


def test_log_loss_clips_impossible_boundary_predictions_to_a_finite_value() -> None:
    loss = binary_log_loss((1, 0), (0.0, 1.0))

    assert math.isfinite(loss)
    expected = -(math.log(EPSILON) + math.log1p(-(1.0 - EPSILON))) / 2

    assert loss == pytest.approx(expected)


@pytest.mark.parametrize("probability", [math.nan, math.inf, -math.inf])
def test_nonfinite_probability_is_rejected(probability: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        clip_probability(probability)


def test_relative_improvement_requires_one_percent_loss_reduction_at_default_threshold() -> None:
    assert meets_relative_improvement(0.99, 1.0)
    assert not meets_relative_improvement(0.9900001, 1.0)
