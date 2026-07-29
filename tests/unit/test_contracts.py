import datetime

import pytest

from mlb_predictor.contracts import (
    EXCLUDED_GAME_TYPES,
    INCLUDED_GAME_TYPES,
    FeatureSnapshot,
    GameStatus,
    PopulationGame,
    PopulationRequest,
    PopulationSnapshot,
    PredictionRow,
    WarningCode,
    validate_home_win_probability,
)
from mlb_predictor.errors import ContractViolationError, GameTypeError, TimestampError

UTC_START = datetime.datetime(2025, 4, 1, 17, tzinfo=datetime.UTC)


def _population_game(game_pk: int = 100) -> PopulationGame:
    return PopulationGame(
        game_pk=game_pk,
        official_start_utc=UTC_START,
        game_type="R",
        status=GameStatus.PREVIEW,
        away_team="Away",
        home_team="Home",
        game_date=UTC_START.date(),
    )


def test_population_request_and_game_types_are_sealed() -> None:
    request = PopulationRequest(local_date=UTC_START.date(), zone="America/New_York")

    assert request.game_types == INCLUDED_GAME_TYPES == ("R", "F", "D", "L", "W")
    for game_type in EXCLUDED_GAME_TYPES:
        with pytest.raises(GameTypeError, match="excluded game type"):
            PopulationGame(
                game_pk=100,
                official_start_utc=UTC_START,
                game_type=game_type,
                status=GameStatus.PREVIEW,
                away_team="Away",
                home_team="Home",
                game_date=UTC_START.date(),
            )
    with pytest.raises(GameTypeError, match="sealed order"):
        PopulationRequest(
            local_date=UTC_START.date(),
            zone="America/New_York",
            game_types=("F", "R", "D", "L", "W"),
        )


def test_contract_timestamps_must_be_explicit_utc() -> None:
    with pytest.raises(TimestampError, match="UTC"):
        PopulationGame(
            game_pk=100,
            official_start_utc=datetime.datetime(2025, 4, 1, 13),  # noqa: DTZ001
            game_type="R",
            status=GameStatus.PREVIEW,
            away_team="Away",
            home_team="Home",
            game_date=UTC_START.date(),
        )

    snapshot = FeatureSnapshot(
        values=(1,),
        order=("rating",),
        feature_observation_ids=("observation-1",),
        max_available_at=UTC_START - datetime.timedelta(seconds=1),
    )
    with pytest.raises(TimestampError, match="before"):
        snapshot.require_before(UTC_START - datetime.timedelta(seconds=1))


def test_prediction_probabilities_are_complementary_and_winner_matches() -> None:
    assert validate_home_win_probability(0.6) == (0.4, 0.6)
    row = PredictionRow(
        game_pk=100,
        official_start_utc=UTC_START,
        away_team="Away",
        home_team="Home",
        away_win_probability=0.4,
        home_win_probability=0.6,
        predicted_winner="Home",
        warnings=(WarningCode.CACHED_PREGAME,),
        model_version="model-1",
        status=GameStatus.PREVIEW,
    )
    assert row.predicted_winner == "Home"

    with pytest.raises(ContractViolationError, match="sum to one"):
        PredictionRow(
            game_pk=100,
            official_start_utc=UTC_START,
            away_team="Away",
            home_team="Home",
            away_win_probability=0.41,
            home_win_probability=0.6,
            predicted_winner="Home",
            warnings=(),
            model_version="model-1",
            status=GameStatus.PREVIEW,
        )


def test_population_snapshot_requires_ordered_game_and_observation_identity() -> None:
    game = _population_game()
    snapshot = PopulationSnapshot(
        snapshot_id="snapshot-1",
        zone="America/New_York",
        local_date=UTC_START.date(),
        observed_at=UTC_START,
        expected_game_pks=(game.game_pk,),
        games=(game,),
        observation_ids=("observation-1",),
    )
    assert snapshot.games == (game,)

    with pytest.raises(ContractViolationError, match="exactly match"):
        PopulationSnapshot(
            snapshot_id="snapshot-1",
            zone="America/New_York",
            local_date=UTC_START.date(),
            observed_at=UTC_START,
            expected_game_pks=(101,),
            games=(game,),
            observation_ids=("observation-1",),
        )
