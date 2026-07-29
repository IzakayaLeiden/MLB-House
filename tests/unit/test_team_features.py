import datetime

import pytest

from mlb_predictor.features.team import build_team_features

TARGET = datetime.datetime(2025, 6, 1, 18, tzinfo=datetime.UTC)


def game(pk, *, game_type="R", start=None, completed=None, won=True, runs_for=5, runs_against=3):
    start = start or TARGET - datetime.timedelta(days=pk + 1)
    return {
        "game_pk": pk,
        "game_type": game_type,
        "team_id": 1,
        "final": True,
        "official_start_utc": start,
        "completed_at": completed or start + datetime.timedelta(hours=3),
        "season": 2025,
        "won": won,
        "runs_scored": runs_for,
        "runs_allowed": runs_against,
    }


def test_team_features_use_nine_game_imputation_and_ten_game_hand_calculation():
    nine = [game(pk, won=pk <= 5, runs_for=pk, runs_against=0) for pk in range(1, 10)]
    assert build_team_features(
        team_id=1, target_start_utc=TARGET, target_season=2025, history=nine
    ).values() == (0.5, 1.0, 0.0, 1.0, 0.5, 1.0)

    ten = nine + [game(10, won=False, runs_for=10, runs_against=0)]
    assert build_team_features(
        team_id=1, target_start_utc=TARGET, target_season=2025, history=ten
    ).values() == (0.5, 0.0, 5.5, 0.0, 0.5, 0.0)


@pytest.mark.parametrize("game_type", ["R", "F", "D", "L", "W"])
def test_team_features_include_each_supported_game_type(game_type):
    history = [game(pk, game_type=game_type) for pk in range(1, 11)]
    result = build_team_features(
        team_id=1, target_start_utc=TARGET, target_season=2025, history=history
    )
    assert result.values() == (1.0, 0.0, 2.0, 0.0, 1.0, 0.0)


@pytest.mark.parametrize("game_type", ["S", "E", "A"])
def test_team_features_exclude_non_model_game_types(game_type):
    history = [game(pk, game_type=game_type) for pk in range(1, 11)]
    result = build_team_features(
        team_id=1, target_start_utc=TARGET, target_season=2025, history=history
    )
    assert result.values() == (0.5, 1.0, 0.0, 1.0, 0.5, 1.0)


def test_team_features_require_completion_before_cutoff_and_reject_equal_start():
    eligible = [game(pk) for pk in range(1, 9)]
    completed_at_cutoff = game(9, completed=TARGET)
    simultaneous = game(10, start=TARGET, completed=TARGET - datetime.timedelta(minutes=1))
    result = build_team_features(
        team_id=1,
        target_start_utc=TARGET,
        target_season=2025,
        history=eligible + [completed_at_cutoff, simultaneous],
    )
    assert result.values() == (0.5, 1.0, 0.0, 1.0, 0.5, 1.0)
