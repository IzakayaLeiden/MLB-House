from copy import deepcopy
from datetime import UTC, datetime

import pytest

from mlb_predictor.data.collector import AppendOnlyObservationStore
from mlb_predictor.data.historical import HistoricalScheduleIngestor, parse_historical_schedule
from mlb_predictor.data.version import canonical_json, sha256_hex
from mlb_predictor.features.historical import (
    build_historical_team_rows,
    build_live_team_vector,
)
from mlb_predictor.features.team import team_feature_sources
from mlb_predictor.mlb.client import FetchResult


def _game(
    *,
    game_pk: int = 449244,
    start: str,
    away_score: int,
    home_score: int,
    game_type: str = "R",
    completed_at: str | None = None,
) -> dict:
    return {
        "gamePk": game_pk,
        "gameDate": start,
        "season": "2016",
        "gameType": game_type,
        "status": {
            "abstractGameState": "Final",
            "detailedState": "Final",
            "codedGameState": "F",
            **({} if completed_at is None else {"completedAt": completed_at}),
        },
        "teams": {
            "away": {"team": {"id": 112, "name": "Chicago Cubs"}},
            "home": {"team": {"id": 134, "name": "Pittsburgh Pirates"}},
        },
        "linescore": {"teams": {"away": {"runs": away_score}, "home": {"runs": home_score}}},
    }


def _payload(*games: dict) -> dict:
    return {"dates": [{"games": list(games)}]}


def test_historical_ingestion_parses_the_committed_body_not_client_payload(tmp_path) -> None:
    body_payload = _payload(
        _game(
            start="2016-07-23T23:10:00+00:00",
            away_score=3,
            home_score=4,
        )
    )
    params = {
        "sportId": "1",
        "startDate": "2016-01-01",
        "endDate": "2016-12-31",
        "gameType": "R,F,D,L,W",
        "hydrate": "linescore",
    }
    result = FetchResult(
        endpoint="schedule",
        params=params,
        request_hash=sha256_hex({"endpoint": "schedule", "params": params}),
        status=200,
        headers={},
        fetched_at=datetime(2016, 7, 24, tzinfo=UTC),
        body=canonical_json(body_payload),
        payload={"dates": []},
    )

    class Client:
        def fetch(self, endpoint: str, received_params: dict[str, object]) -> FetchResult:
            assert endpoint == "schedule"
            assert received_params == params
            return result

    games = HistoricalScheduleIngestor(
        Client(),
        observation_store=AppendOnlyObservationStore(tmp_path / "vault"),
        clock=lambda: datetime(2016, 7, 24, tzinfo=UTC),
    ).season(2016)

    assert tuple(game.game_pk for game in games) == (449244,)
    assert games[0].observation_ids


def test_tied_final_is_excluded_from_decided_training_population() -> None:
    tied = _game(start="2016-09-29T23:05:00+00:00", away_score=1, home_score=1)
    tied["status"]["reason"] = "Tied"

    assert parse_historical_schedule(_payload(tied)) == ()


def test_rescheduled_duplicate_with_different_start_is_rejected() -> None:
    original = _game(start="2016-07-23T23:10:00+00:00", away_score=3, home_score=4)
    resumed = deepcopy(original)
    resumed["gameDate"] = "2016-07-24T18:10:00+00:00"

    with pytest.raises(ValueError, match="conflicting duplicate gamePk"):
        parse_historical_schedule(_payload(resumed, original))


def test_conflicting_duplicate_game_is_rejected() -> None:
    original = _game(start="2016-07-23T23:10:00+00:00", away_score=3, home_score=4)
    conflicting = _game(start="2016-07-24T18:10:00+00:00", away_score=5, home_score=4)

    with pytest.raises(ValueError, match="conflicting duplicate gamePk"):
        parse_historical_schedule(_payload(original, conflicting))


def test_missing_schedule_completion_timestamp_remains_unproven() -> None:
    game = _game(start="2016-07-23T23:10:00+00:00", away_score=3, home_score=4)

    parsed = parse_historical_schedule(_payload(game))

    assert parsed[0].completed_at is None


def test_schedule_completion_timestamp_is_preserved() -> None:
    game = _game(
        start="2016-07-23T23:10:00+00:00",
        completed_at="2016-07-24T02:10:00+00:00",
        away_score=3,
        home_score=4,
    )

    assert parse_historical_schedule(_payload(game))[0].completed_at == datetime.fromisoformat(
        "2016-07-24T02:10:00+00:00"
    )


def test_late_completion_is_not_feature_lineage_for_earlier_target() -> None:
    prior = _game(
        game_pk=1,
        start="2016-07-23T23:10:00+00:00",
        completed_at="2016-07-24T04:10:00+00:00",
        away_score=3,
        home_score=4,
    )
    target = _game(
        game_pk=2,
        start="2016-07-24T01:10:00+00:00",
        completed_at="2016-07-24T05:10:00+00:00",
        away_score=3,
        home_score=4,
    )

    rows = build_historical_team_rows(parse_historical_schedule(_payload(prior, target)))

    assert next(row for row in rows if row.game_pk == 2).feature_game_pks == ()


class _Observation:
    def __init__(self, observation_id: str) -> None:
        self.observation_id = observation_id


def test_feature_lineage_contains_only_consumed_prior_observations() -> None:
    prior_games = tuple(
        parse_historical_schedule(
            _payload(
                _game(
                    game_pk=game_pk,
                    start=f"2016-07-{game_pk:02d}T20:10:00+00:00",
                    completed_at=f"2016-07-{game_pk:02d}T23:10:00+00:00",
                    away_score=3,
                    home_score=4,
                )
            ),
            observation=_Observation(f"prior-{game_pk}"),
            request_hash=f"request-{game_pk}",
        )[0]
        for game_pk in range(1, 11)
    )
    target = parse_historical_schedule(
        _payload(
            _game(
                game_pk=11,
                start="2016-08-01T20:10:00+00:00",
                completed_at="2016-08-01T23:10:00+00:00",
                away_score=3,
                home_score=4,
            )
        ),
        observation=_Observation("target"),
        request_hash="target-request",
    )[0]

    row = next(
        row for row in build_historical_team_rows((*prior_games, target)) if row.game_pk == 11
    )

    assert row.feature_game_pks == tuple(range(1, 11))
    assert row.feature_observation_ids == tuple(f"prior-{game_pk}" for game_pk in range(1, 11))
    assert row.target_observation_ids == ("target",)
    assert row.feature_request_hashes == tuple(f"request-{game_pk}" for game_pk in range(1, 11))
    assert row.target_request_hashes == ("target-request",)


@pytest.mark.parametrize("count", (0, 1, 9, 10))
def test_team_lineage_matches_thresholded_numeric_sources(count: int) -> None:
    target_start = datetime.fromisoformat("2025-06-20T18:00:00+00:00")
    history = [
        {
            "game_pk": game_pk,
            "game_type": "R",
            "team_id": 1,
            "final": True,
            "official_start_utc": target_start.replace(day=game_pk),
            "completed_at": target_start.replace(day=game_pk, hour=22),
            "season": 2025,
            "won": True,
            "runs_scored": 4,
            "runs_allowed": 3,
        }
        for game_pk in range(1, count + 1)
    ]

    sources = team_feature_sources(
        team_id=1,
        target_start_utc=target_start,
        target_season=2025,
        history=history,
    )

    assert tuple(source["game_pk"] for source in sources) == (
        tuple(range(1, 11)) if count == 10 else ()
    )


def test_team_lineage_keeps_only_the_passing_rolling_branch() -> None:
    target_start = datetime.fromisoformat("2025-06-20T18:00:00+00:00")
    history = [
        {
            "game_pk": game_pk,
            "game_type": "R",
            "team_id": 1,
            "final": True,
            "official_start_utc": target_start.replace(day=game_pk),
            "completed_at": target_start.replace(day=game_pk, hour=22),
            "season": 2024 if game_pk < 10 else 2025,
            "won": True,
            "runs_scored": 4,
            "runs_allowed": 3,
        }
        for game_pk in range(1, 11)
    ]

    sources = team_feature_sources(
        team_id=1,
        target_start_utc=target_start,
        target_season=2025,
        history=history,
    )

    assert tuple(source["game_pk"] for source in sources) == tuple(range(1, 11))


@pytest.mark.parametrize("game_type", ("S", "E", "A"))
def test_excluded_historical_target_game_types_are_omitted(game_type: str) -> None:
    game = _game(
        start="2016-07-23T23:10:00+00:00",
        away_score=3,
        home_score=4,
        game_type=game_type,
    )

    assert parse_historical_schedule(_payload(game)) == ()


def test_unknown_historical_target_game_type_fails() -> None:
    game = _game(
        start="2016-07-23T23:10:00+00:00",
        away_score=3,
        home_score=4,
        game_type="X",
    )

    with pytest.raises(ValueError, match="HISTORICAL_GAME_TYPE_UNKNOWN"):
        parse_historical_schedule(_payload(game))


@pytest.mark.parametrize("game_type", ("S", "X"))
def test_live_target_game_type_must_be_eligible(game_type: str) -> None:
    with pytest.raises(ValueError, match="LIVE_TARGET_GAME_TYPE_INELIGIBLE"):
        build_live_team_vector(
            game_pk=1,
            official_start_utc=datetime.fromisoformat("2016-07-24T01:10:00+00:00"),
            season=2016,
            game_type=game_type,
            home_team_id=134,
            away_team_id=112,
            prior_finals=(),
        )
