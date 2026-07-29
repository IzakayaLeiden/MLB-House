import datetime
from zoneinfo import ZoneInfo

import pytest

from mlb_predictor.contracts import GameStatus, PopulationGame, PopulationSnapshot
from mlb_predictor.errors import (
    ArtifactError,
    ContractViolationError,
    PredictionUnavailableError,
    SchemaError,
)
from mlb_predictor.prediction.service import PredictionService

ZONE = ZoneInfo("America/New_York")
SELECTED_DATE = datetime.date(2026, 4, 2)
NOW = datetime.datetime(2026, 4, 2, 16, tzinfo=datetime.UTC)


def game(
    game_pk: int,
    start: str | None,
    *,
    game_type: str = "R",
    detailed: str = "Scheduled",
    abstract: str = "Preview",
    start_tbd: bool = False,
    official_date: str | None = None,
    reschedule_date: str | None = None,
) -> dict[str, object]:
    return {
        "gamePk": game_pk,
        "gameDate": start,
        "gameType": game_type,
        "officialDate": official_date,
        "rescheduleDate": reschedule_date,
        "teams": {
            "away": {"team": {"name": f"Away {game_pk}"}},
            "home": {"team": {"name": f"Home {game_pk}"}},
        },
        "status": {
            "detailedState": detailed,
            "abstractGameState": abstract,
            "startTimeTBD": start_tbd,
        },
    }


class Port:
    def __init__(
        self,
        games: list[dict[str, object]],
        *,
        cached: dict[int, object] | None = None,
        failure: Exception | None = None,
    ) -> None:
        self.games = games
        self.cached = cached or {}
        self.failure = failure
        self.population_args: tuple[datetime.datetime, datetime.datetime, ZoneInfo] | None = None
        self.acquired: list[tuple[int, datetime.datetime]] = []
        self.model_inputs: list[object] = []

    def population(self, start: datetime.datetime, end: datetime.datetime, zone: ZoneInfo):
        self.population_args = (start, end, zone)
        return self.games

    def cached_feature(
        self, game_pk: int, model_version: str, official_start: datetime.datetime
    ) -> object | None:
        return self.cached.get(game_pk)

    def acquire_feature(self, game_pk: int, official_start: datetime.datetime) -> object:
        self.acquired.append((game_pk, official_start))
        return ("feature", game_pk, official_start)

    def predict(self, feature_snapshot: object) -> object:
        self.model_inputs.append(feature_snapshot)
        if self.failure:
            raise self.failure
        return 0.7

    def model_version(self) -> str:
        return "promoted-v1"


def service(port: Port) -> PredictionService:
    return PredictionService(port, now=lambda: NOW)


@pytest.mark.parametrize("game_type", ("R", "F", "D", "L", "W"))
def test_all_and_only_supported_game_types_are_eligible(game_type: str) -> None:
    port = Port([game(1, "2026-04-02T20:00:00Z", game_type=game_type)])

    result = service(port).predict(SELECTED_DATE, ZONE)

    assert result.exit_code == 0
    assert [row.game_pk for row in result.rows] == [1]


@pytest.mark.parametrize("game_type", ("S", "E", "A"))
def test_excluded_game_types_do_not_produce_rows(game_type: str) -> None:
    result = service(Port([game(1, "2026-04-02T20:00:00Z", game_type=game_type)])).predict(
        SELECTED_DATE, ZONE
    )

    assert result.no_games is True
    assert result.rows == ()


@pytest.mark.parametrize("game_type", ("X", "r", "s"))
def test_unknown_or_noncanonical_game_type_is_a_hard_schema_failure(game_type: str) -> None:
    with pytest.raises(SchemaError, match="unknown gameType"):
        service(Port([game(1, "2026-04-02T20:00:00Z", game_type=game_type)])).predict(
            SELECTED_DATE, ZONE
        )


@pytest.mark.parametrize(
    ("detailed", "abstract"),
    [(None, "Preview"), ("Scheduled", None)],
)
def test_malformed_status_is_a_hard_schema_failure(detailed: object, abstract: object) -> None:
    with pytest.raises(SchemaError, match="status"):
        service(
            Port(
                [
                    game(
                        1,
                        "2026-04-02T20:00:00Z",
                        detailed=detailed,
                        abstract=abstract,
                    )
                ]
            )
        ).predict(SELECTED_DATE, ZONE)


@pytest.mark.parametrize(
    ("detailed", "abstract", "available"),
    [
        ("Postponed", "Final", True),
        ("Cancelled", "Live", False),
        ("Final", "Preview", True),
    ],
)
def test_contradictory_status_markers_never_acquire_fresh_features(
    detailed: str, abstract: str, available: bool
) -> None:
    port = Port(
        [
            game(
                1,
                "2026-04-02T20:00:00Z",
                detailed=detailed,
                abstract=abstract,
            )
        ],
        cached={1: "cached-feature"},
    )

    result = service(port).predict(SELECTED_DATE, ZONE)

    assert result.rows[0].available is available
    assert port.acquired == []


def test_widened_population_window_filters_to_selected_local_date() -> None:
    port = Port(
        [
            game(1, "2026-04-01T03:59:59Z"),  # Before local D-1 boundary.
            game(2, "2026-04-02T04:00:00Z"),  # Local midnight on selected date.
            game(3, "2026-04-03T03:59:59Z"),  # Last instant in selected local date.
            game(4, "2026-04-03T04:00:00Z"),  # Local D+1 boundary.
            game(5, "2026-04-04T20:00:00Z", detailed="Postponed", abstract="Preview"),
        ]
    )

    result = service(port).predict(SELECTED_DATE, ZONE)

    assert port.population_args is not None
    start, end, zone = port.population_args
    assert (start, end, zone) == (
        datetime.datetime(2026, 4, 1, 4, tzinfo=datetime.UTC),
        datetime.datetime(2026, 4, 4, 4, tzinfo=datetime.UTC),
        ZONE,
    )
    assert [row.game_pk for row in result.rows] == [2, 3]


def test_mixed_slate_handles_preview_started_cache_cold_cancelled_and_tbd() -> None:
    port = Port(
        [
            game(10, "2026-04-02T20:00:00Z"),
            game(11, "2026-04-02T12:00:00Z", abstract="Final"),
            game(12, "2026-04-02T13:00:00Z", abstract="Live", detailed="In Progress"),
            game(13, "2026-04-02T20:00:00Z", detailed="Cancelled", abstract="Final"),
            game(14, None, detailed="Postponed", abstract="Preview", official_date="2026-04-02"),
            game(15, "2026-04-03T20:00:00Z", detailed="Postponed", abstract="Preview"),
        ],
        cached={11: "cached-feature"},
    )

    result = service(port).predict(SELECTED_DATE, ZONE)
    rows = {row.game_pk: row for row in result.rows}

    assert result.exit_code == 2
    assert sorted(rows) == [10, 11, 12, 13, 14]
    assert port.acquired == [(10, datetime.datetime(2026, 4, 2, 20, tzinfo=datetime.UTC))]
    assert port.model_inputs == [
        ("feature", 10, datetime.datetime(2026, 4, 2, 20, tzinfo=datetime.UTC)),
        "cached-feature",
    ]
    assert rows[11].warnings == ("CACHED_PREGAME",)
    assert rows[12].available is False and "UNAVAILABLE_AFTER_START" in rows[12].warnings
    assert rows[13].available is False and "GAME_CANCELLED" in rows[13].warnings
    assert rows[14].available is False
    assert rows[14].warnings == ("GAME_POSTPONED", "START_TIME_TBD")


def test_postponed_game_with_retained_start_never_acquires_features() -> None:
    port = Port(
        [
            game(
                20,
                "2026-04-02T20:00:00Z",
                detailed="Postponed",
                abstract="Preview",
            )
        ]
    )

    result = service(port).predict(SELECTED_DATE, ZONE)

    assert result.exit_code == 2
    assert result.rows[0].status == "POSTPONED"
    assert result.rows[0].available is False
    assert result.rows[0].warnings == ("GAME_POSTPONED",)
    assert port.acquired == []


def test_outside_rescheduled_game_is_preserved_as_an_unavailable_row() -> None:
    result = service(
        Port(
            [
                game(
                    15,
                    "2026-04-03T20:00:00Z",
                    detailed="Postponed",
                    abstract="Preview",
                    official_date="2026-04-02",
                    reschedule_date="2026-04-03",
                ),
            ]
        )
    ).predict(SELECTED_DATE, ZONE)

    assert [(row.game_pk, row.status, row.available, row.warnings) for row in result.rows] == [
        (15, "OUTSIDE_RESCHEDULED_DATE", False, ("OUTSIDE_RESCHEDULED_DATE",)),
    ]


def test_empty_slate_and_missing_model_fail_closed_before_population() -> None:
    empty = service(Port([])).predict(SELECTED_DATE, ZONE)
    assert empty.no_games is True and empty.exit_code == 0

    class MissingModelPort(Port):
        def model_version(self) -> str:
            return ""

    port = MissingModelPort([game(1, "2026-04-02T20:00:00Z")])
    with pytest.raises(ArtifactError, match="promoted model version is missing"):
        service(port).predict(SELECTED_DATE, ZONE)
    assert port.population_args is None


def test_artifact_failure_has_priority_over_partial_availability_exit() -> None:
    with pytest.raises(ArtifactError, match="corrupt artifact"):
        service(
            Port(
                [
                    game(1, "2026-04-02T12:00:00Z", abstract="Final"),
                    game(2, "2026-04-02T20:00:00Z"),
                ],
                failure=ArtifactError("corrupt artifact"),
            )
        ).predict(SELECTED_DATE, ZONE)


@pytest.mark.parametrize(
    "probability", (True, "0.7", float("nan"), float("inf"), 10**1000, -0.1, 1.1)
)
def test_invalid_model_probability_is_a_transactional_contract_failure(probability: object) -> None:
    class InvalidProbabilityPort(Port):
        def predict(self, feature_snapshot: object) -> object:
            super().predict(feature_snapshot)
            return probability

    with pytest.raises(ContractViolationError, match="model returned an invalid probability"):
        service(
            InvalidProbabilityPort(
                [
                    game(1, "2026-04-02T12:00:00Z", abstract="Final"),
                    game(2, "2026-04-02T20:00:00Z"),
                ],
                cached={1: "cached-feature"},
            )
        ).predict(SELECTED_DATE, ZONE)


@pytest.mark.parametrize(
    ("abstract", "detailed"),
    (("Live", "In Progress"), ("Final", "Final")),
)
def test_live_and_final_games_with_future_timestamps_are_cache_only(
    abstract: str, detailed: str
) -> None:
    port = Port(
        [game(1, "2026-04-02T20:00:00Z", abstract=abstract, detailed=detailed)],
        cached={1: "cached-feature"},
    )

    result = service(port).predict(SELECTED_DATE, ZONE)

    assert result.exit_code == 0
    assert port.acquired == []
    assert port.model_inputs == ["cached-feature"]
    assert result.rows[0].warnings == ("CACHED_PREGAME",)


@pytest.mark.parametrize("start_time_tbd", (None, 1, "true"))
def test_non_boolean_start_time_tbd_is_a_hard_schema_failure(start_time_tbd: object) -> None:
    raw = game(1, "2026-04-02T20:00:00Z")
    raw["status"]["startTimeTBD"] = start_time_tbd  # type: ignore[index]

    with pytest.raises(SchemaError, match="startTimeTBD is not a boolean"):
        service(Port([raw])).predict(SELECTED_DATE, ZONE)


def test_missing_start_time_tbd_is_treated_as_false() -> None:
    raw = game(1, "2026-04-02T20:00:00Z")
    del raw["status"]["startTimeTBD"]  # type: ignore[index]

    result = service(Port([raw])).predict(SELECTED_DATE, ZONE)

    assert result.exit_code == 0
    assert result.rows[0].status == "PREVIEW"
    assert result.rows[0].warnings == ()


def test_acquisition_unavailability_is_per_game_and_preserves_mixed_slate() -> None:
    class UnavailablePort(Port):
        def acquire_feature(self, game_pk: int, official_start: datetime.datetime) -> object:
            if game_pk == 1:
                raise PredictionUnavailableError("missing pregame evidence")
            return super().acquire_feature(game_pk, official_start)

    result = service(
        UnavailablePort(
            [
                game(1, "2026-04-02T20:00:00Z"),
                game(2, "2026-04-02T21:00:00Z"),
            ]
        )
    ).predict(SELECTED_DATE, ZONE)

    assert result.exit_code == 2
    assert [row.available for row in result.rows] == [False, True]
    assert "PREDICTION_UNAVAILABLE:PredictionUnavailableError" in result.rows[0].warnings


def test_malformed_population_game_fails_closed_instead_of_no_games() -> None:
    with pytest.raises(SchemaError, match="not an object"):
        service(Port([object()])).predict(SELECTED_DATE, ZONE)


def test_population_snapshot_never_enters_acquisition_or_model_input() -> None:
    snapshot = PopulationSnapshot(
        snapshot_id="population-1",
        zone="America/New_York",
        local_date=SELECTED_DATE,
        observed_at=NOW,
        expected_game_pks=(1,),
        games=(
            PopulationGame(
                1,
                datetime.datetime(2026, 4, 2, 20, tzinfo=datetime.UTC),
                "R",
                GameStatus.PREVIEW,
                "Away",
                "Home",
                SELECTED_DATE,
            ),
        ),
        observation_ids=("observation-1",),
    )
    port = Port([game(1, "2026-04-02T20:00:00Z")])

    result = service(port).predict(SELECTED_DATE, ZONE)

    assert result.exit_code == 0
    assert snapshot not in port.model_inputs
    assert all(
        snapshot not in value if isinstance(value, tuple) else value is not snapshot
        for value in port.model_inputs
    )
    assert port.acquired == [(1, datetime.datetime(2026, 4, 2, 20, tzinfo=datetime.UTC))]
