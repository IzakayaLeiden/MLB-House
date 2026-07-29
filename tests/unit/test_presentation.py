from datetime import UTC, datetime
from io import StringIO

import pytest

from mlb_predictor.presentation import (
    COLUMNS,
    NA,
    PresentedPrediction,
    format_prediction,
    write_no_games,
    write_predictions,
)


def test_prediction_output_has_exact_ten_column_schema_and_sorted_warnings() -> None:
    row = PresentedPrediction(
        game_pk=7,
        start_time=datetime(2026, 4, 2, 17, 5, tzinfo=UTC),
        away_team="Away",
        home_team="Home",
        home_win_probability=0.5,
        warnings=("Z_WARNING", "A_WARNING", "Z_WARNING"),
        model_version="model-42",
        status="PREVIEW",
    )

    assert COLUMNS == (
        "game_pk",
        "start_time",
        "away_team",
        "home_team",
        "away_win_probability",
        "home_win_probability",
        "predicted_winner",
        "warnings",
        "model_version",
        "status",
    )
    assert format_prediction(row) == (
        "7",
        "2026-04-02T17:05:00+00:00",
        "Away",
        "Home",
        "0.5",
        "0.5",
        "Home",
        "A_WARNING|Z_WARNING",
        "model-42",
        "PREVIEW",
    )
    output = StringIO()
    write_predictions((row,), output)
    assert [line.split("\t") for line in output.getvalue().splitlines()] == [
        list(COLUMNS),
        list(format_prediction(row)),
    ]


def test_unavailable_prediction_uses_na_for_prediction_and_model_version() -> None:
    row = PresentedPrediction(
        game_pk=8,
        start_time=None,
        away_team="Away",
        home_team="Home",
        home_win_probability=None,
        warnings=(),
        model_version="must-not-display",
        status="TBD",
        available=False,
    )

    formatted = format_prediction(row)

    assert formatted[1] == NA
    assert formatted[4:7] == (NA, NA, NA)
    assert formatted[7:9] == ("none", NA)


def test_no_games_output_is_header_followed_by_single_sentinel() -> None:
    output = StringIO()

    write_no_games(output)

    assert output.getvalue() == "\t".join(COLUMNS) + "\nNO_GAMES\n"


@pytest.mark.parametrize("probability", (-0.01, 1.01, float("nan"), float("inf")))
def test_invalid_probability_is_rejected(probability: float) -> None:
    row = PresentedPrediction(
        game_pk=9,
        start_time=datetime.now(UTC),
        away_team="Away",
        home_team="Home",
        home_win_probability=probability,
        warnings=(),
        model_version="v1",
        status="PREVIEW",
    )

    with pytest.raises(ValueError, match="finite and within"):
        format_prediction(row)
