import datetime

import pytest

from mlb_predictor.features.starter import build_starter_features, parse_innings_to_outs

TARGET = datetime.datetime(2025, 6, 1, 18, tzinfo=datetime.UTC)


def start(pk, *, game_type="R", innings="5.0", earned_runs=1, walks=2, hits=4):
    official_start = TARGET - datetime.timedelta(days=pk + 1)
    return {
        "game_pk": pk,
        "game_type": game_type,
        "starter_id": 9,
        "final": True,
        "official_start_utc": official_start,
        "completed_at": official_start + datetime.timedelta(hours=3),
        "innings_pitched": innings,
        "earned_runs": earned_runs,
        "walks": walks,
        "hits": hits,
    }


@pytest.mark.parametrize(("innings", "outs"), [(5, 15), (5.0, 15), (5.1, 16), (5.2, 17)])
def test_parse_innings_uses_mlb_base_three_not_decimal(innings, outs):
    assert parse_innings_to_outs(innings) == outs


@pytest.mark.parametrize("innings", ["5.3", 5.3, "5.00"])
def test_parse_innings_rejects_invalid_tokens(innings):
    with pytest.raises(ValueError, match="STARTER_INNINGS_INVALID"):
        parse_innings_to_outs(innings)


def test_parse_innings_rejects_boolean_type():
    with pytest.raises(TypeError, match="STARTER_INNINGS_INVALID"):
        parse_innings_to_outs(True)


def test_starter_features_use_two_start_imputation_and_three_start_era_whip():
    two = [start(1), start(2)]
    assert build_starter_features(
        starter_id=9, target_start_utc=TARGET, target_season=2025, history=two
    ).values() == (
        4.5,
        1.0,
        1.3,
        1.0,
    )

    three = [
        start(1, innings="5.0", earned_runs=2, walks=1, hits=4),
        start(2, innings="5.1", earned_runs=1, walks=2, hits=3),
        start(3, innings="5.2", earned_runs=3, walks=0, hits=5),
    ]
    # Six earned runs and 15 baserunners over 48 outs.
    result = build_starter_features(
        starter_id=9, target_start_utc=TARGET, target_season=2025, history=three
    )
    assert result.values() == (3.375, 0.0, 0.9375, 0.0)


@pytest.mark.parametrize("game_type", ["R", "F", "D", "L", "W"])
def test_starter_features_include_each_supported_game_type(game_type):
    result = build_starter_features(
        starter_id=9,
        target_start_utc=TARGET,
        target_season=2025,
        history=[start(pk, game_type=game_type) for pk in range(1, 4)],
    )
    assert result.values() == (1.8, 0.0, 1.2, 0.0)


@pytest.mark.parametrize("game_type", ["S", "E", "A"])
def test_starter_features_exclude_non_model_game_types(game_type):
    result = build_starter_features(
        starter_id=9,
        target_start_utc=TARGET,
        target_season=2025,
        history=[start(pk, game_type=game_type) for pk in range(1, 4)],
    )
    assert result.values() == (4.5, 1.0, 1.3, 1.0)


def test_starter_history_starts_at_prior_season_boundary():
    boundary = start(3)
    boundary["official_start_utc"] = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
    boundary["completed_at"] = boundary["official_start_utc"] + datetime.timedelta(hours=3)
    history = [start(1), start(2), boundary]

    included = build_starter_features(
        starter_id=9, target_start_utc=TARGET, target_season=2025, history=history
    )
    assert included.values() == (1.8, 0.0, 1.2, 0.0)

    boundary["official_start_utc"] = datetime.datetime(2023, 12, 31, tzinfo=datetime.UTC)
    boundary["completed_at"] = boundary["official_start_utc"] + datetime.timedelta(hours=3)
    excluded = build_starter_features(
        starter_id=9, target_start_utc=TARGET, target_season=2025, history=history
    )
    assert excluded.values() == (4.5, 1.0, 1.3, 1.0)
