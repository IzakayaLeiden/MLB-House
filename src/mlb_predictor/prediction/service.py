"""Leakage-safe live prediction orchestration.

The service deliberately treats current population data as display/routing data.  A
model is only called with a cached or newly acquired pregame feature snapshot.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from ..contracts import (
    EXCLUDED_GAME_TYPE_SET,
    INCLUDED_GAME_TYPE_SET,
    validate_home_win_probability,
)
from ..errors import ArtifactError, ContractViolationError, PredictionUnavailableError, SchemaError
from ..presentation import PresentedPrediction

INCLUDED_GAME_TYPES = INCLUDED_GAME_TYPE_SET
EXCLUDED_GAME_TYPES = EXCLUDED_GAME_TYPE_SET


class PredictionPort(Protocol):
    """Boundary implemented by transport, feature, cache, and model layers."""

    def population(
        self, start: datetime, end: datetime, zone: ZoneInfo
    ) -> Iterable[Mapping[str, Any]]: ...

    def cached_feature(
        self, game_pk: int, model_version: str, official_start: datetime
    ) -> Any | None: ...

    def acquire_feature(self, game_pk: int, official_start: datetime) -> Any: ...

    def predict(self, feature_snapshot: Any) -> float: ...

    def model_version(self) -> str: ...


@dataclass(frozen=True, slots=True)
class ServiceResult:
    rows: tuple[PresentedPrediction, ...]
    exit_code: int
    warnings: tuple[str, ...] = ()
    no_games: bool = False


@dataclass(frozen=True, slots=True)
class _Game:
    game_pk: int
    start: datetime | None
    away_team: str
    home_team: str
    status: str
    schedule_date: date | None


class PredictionService:
    """Create a complete prediction slate using a narrowly scoped port."""

    def __init__(self, port: PredictionPort, *, now: Callable[[], datetime] | None = None) -> None:
        self._port = port
        self._now = now or (lambda: datetime.now(UTC))

    def predict(self, selected_date: date, zone: ZoneInfo) -> ServiceResult:
        """Predict the selected local calendar date, fail-closed on slate defects."""
        version = self._port.model_version()
        if not version:
            raise ArtifactError("promoted model version is missing")
        start, end = _local_bounds(selected_date, zone)
        # The API range is intentionally widened, then instant-filtered below.
        raw_games = self._port.population(start - timedelta(days=1), end + timedelta(days=1), zone)
        games = _parse_games(raw_games, start, end, selected_date)
        if not games:
            return ServiceResult((), 0, no_games=True)
        results: list[PresentedPrediction] = []
        incomplete = False
        now = _as_utc(self._now())
        for game in games:
            row, is_incomplete = self._predict_game(game, version, now)
            results.append(row)
            incomplete = incomplete or is_incomplete
        return ServiceResult(tuple(results), 2 if incomplete else 0)

    def _predict_game(
        self, game: _Game, model_version: str, now: datetime
    ) -> tuple[PresentedPrediction, bool]:
        warnings: set[str] = set()
        if game.status == "CANCELLED":
            warnings.add("GAME_CANCELLED")
            return self._unavailable(game, warnings), False
        if game.status == "TBD":
            warnings.update(("GAME_POSTPONED", "START_TIME_TBD"))
            return self._unavailable(game, warnings), True
        if game.status == "POSTPONED":
            warnings.add("GAME_POSTPONED")
            return self._unavailable(game, warnings), True
        if game.status == "OUTSIDE_RESCHEDULED_DATE":
            warnings.add("OUTSIDE_RESCHEDULED_DATE")
            return self._unavailable(game, warnings), False
        if game.start is None:
            raise SchemaError("non-TBD game lacks official start")

        cache_only = game.status in {"LIVE", "FINAL"} or game.start <= now
        try:
            if cache_only:
                feature = self._port.cached_feature(game.game_pk, model_version, game.start)
                if feature is None:
                    warnings.add("UNAVAILABLE_AFTER_START")
                    return self._unavailable(game, warnings), True
                warnings.add("CACHED_PREGAME")
            else:
                # No PopulationSnapshot object crosses this boundary.  The port receives
                # only game identity and official start to construct a strict request.
                feature = self._port.acquire_feature(game.game_pk, game.start)
        except PredictionUnavailableError as error:
            # A per-game optional feature miss is incomplete; corrupt artifacts and
            # configuration errors abort transactionally.
            warnings.add(f"PREDICTION_UNAVAILABLE:{type(error).__name__}")
            return self._unavailable(game, warnings), True
        try:
            _, probability = validate_home_win_probability(self._port.predict(feature))
        except ContractViolationError as error:
            raise ContractViolationError("model returned an invalid probability") from error
        return (
            PresentedPrediction(
                game_pk=game.game_pk,
                start_time=game.start,
                away_team=game.away_team,
                home_team=game.home_team,
                home_win_probability=float(probability),
                warnings=tuple(sorted(warnings)),
                model_version=model_version,
                status=game.status,
            ),
            False,
        )

    @staticmethod
    def _unavailable(game: _Game, warnings: set[str]) -> PresentedPrediction:
        return PresentedPrediction(
            game_pk=game.game_pk,
            start_time=game.start,
            away_team=game.away_team,
            home_team=game.home_team,
            home_win_probability=None,
            warnings=tuple(sorted(warnings)),
            model_version=None,
            status=game.status,
            available=False,
        )


def _local_bounds(selected_date: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(selected_date, datetime.min.time(), tzinfo=zone).astimezone(UTC)
    end = datetime.combine(
        selected_date + timedelta(days=1), datetime.min.time(), tzinfo=zone
    ).astimezone(UTC)
    return start, end


def _parse_games(
    raw_games: Iterable[Mapping[str, Any]], start: datetime, end: datetime, selected_date: date
) -> list[_Game]:
    games: list[_Game] = []
    seen: set[int] = set()
    for raw in raw_games:
        if not isinstance(raw, Mapping):
            raise SchemaError("population game is not an object")
        game_type_value = raw.get("gameType")
        if not isinstance(game_type_value, str):
            raise SchemaError("population gameType is invalid")
        game_type = game_type_value
        if game_type not in INCLUDED_GAME_TYPES | EXCLUDED_GAME_TYPES:
            raise SchemaError("unknown gameType in population")
        game = _parse_game(raw, selected_date)
        if game_type in EXCLUDED_GAME_TYPES:
            continue
        if game.game_pk in seen:
            raise SchemaError("duplicate eligible gamePk in population")
        seen.add(game.game_pk)
        if (
            game.status == "TBD"
            and game.schedule_date == selected_date
            or game.start is not None
            and start <= game.start < end
            or game.status == "OUTSIDE_RESCHEDULED_DATE"
        ):
            games.append(game)
    return sorted(games, key=lambda item: item.game_pk)


def _parse_game(raw: Mapping[str, Any], selected_date: date) -> _Game:
    try:
        game_pk = raw["gamePk"]
        teams = raw["teams"]
        if isinstance(game_pk, bool) or not isinstance(game_pk, int) or game_pk <= 0:
            raise ValueError("gamePk is invalid")
        if not isinstance(teams, Mapping):
            raise TypeError("teams is invalid")
        away_data = teams["away"]
        home_data = teams["home"]
        if not isinstance(away_data, Mapping) or not isinstance(home_data, Mapping):
            raise TypeError("team side is invalid")
        away_team = away_data["team"]
        home_team = home_data["team"]
        if not isinstance(away_team, Mapping) or not isinstance(home_team, Mapping):
            raise TypeError("team is invalid")
        away = away_team["name"]
        home = home_team["name"]
        if not isinstance(away, str) or not away or not isinstance(home, str) or not home:
            raise TypeError("team name is invalid")
    except (KeyError, TypeError, ValueError) as error:
        raise SchemaError("population game is missing identity or teams") from error
    status_data = raw.get("status")
    if not isinstance(status_data, Mapping):
        raise SchemaError("population game is missing status")
    start = _parse_start(raw.get("gameDate"))
    schedule_date = _parse_schedule_date(raw.get("officialDate"), "officialDate")
    rescheduled_date = _parse_schedule_date(raw.get("rescheduleDate"), "rescheduleDate")
    start_time_tbd = status_data.get("startTimeTBD", False)
    if not isinstance(start_time_tbd, bool):
        raise SchemaError("startTimeTBD is not a boolean")
    detailed_value = status_data.get("detailedState")
    abstract_value = status_data.get("abstractGameState")
    if not isinstance(detailed_value, str) or not isinstance(abstract_value, str):
        raise SchemaError("population game status fields are invalid")
    detailed = detailed_value
    abstract = abstract_value
    if abstract not in {"Preview", "Live", "Final"}:
        raise SchemaError("unknown or contradictory game status")
    if schedule_date == selected_date and rescheduled_date not in {None, schedule_date}:
        status = "OUTSIDE_RESCHEDULED_DATE"
    elif detailed == "Cancelled":
        status = "CANCELLED"
    elif abstract == "Final" or detailed == "Final":
        status = "FINAL"
    elif abstract == "Live" or detailed == "Suspended":
        status = "LIVE"
    elif (
        (detailed in {"Postponed", "Suspended"} and start is None)
        or start_time_tbd
        or start is None
    ):
        status = "TBD"
    elif detailed == "Postponed":
        status = "POSTPONED"
    else:
        status = "PREVIEW"
    return _Game(game_pk, start, away, home, status, schedule_date)


def _parse_start(value: object) -> datetime | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise SchemaError("gameDate is not an RFC3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise SchemaError("gameDate is not an RFC3339 timestamp") from error
    return _as_utc(parsed)


def _parse_schedule_date(value: object, field: str) -> date | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise SchemaError(f"{field} is not an ISO date")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise SchemaError(f"{field} is not an ISO date") from error


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise SchemaError("timestamp must be timezone-aware")
    return value.astimezone(UTC)
