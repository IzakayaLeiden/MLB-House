"""Canonical historical final-game ingestion from the MLB Stats API schedule endpoint."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol, SupportsIndex, cast

from mlb_predictor.contracts import EXCLUDED_GAME_TYPE_SET, INCLUDED_GAME_TYPE_SET
from mlb_predictor.data.collector import (
    AppendOnlyObservationStore,
    Observation,
    TransportResponse,
)
from mlb_predictor.mlb.client import FetchResult
from mlb_predictor.modeling.holdout import HoldoutCapability


class ScheduleClient(Protocol):
    def fetch(self, endpoint: str, params: Mapping[str, Any]) -> FetchResult: ...


class ObservationReceipt(Protocol):
    """Minimal receipt required to retain observation provenance."""

    @property
    def observation_id(self) -> str: ...


class HistoricalDuplicateConflictError(ValueError):
    """Conflicting decided records share one MLB game identifier."""


@dataclass(frozen=True, slots=True)
class HistoricalGame:
    """A decided MLB game, normalized directly from a hydrated schedule response."""

    game_pk: int
    official_start_utc: datetime
    completed_at: datetime | None
    season: int
    game_type: str
    away_team_id: int
    away_team_name: str
    home_team_id: int
    home_team_name: str
    away_score: int
    home_score: int
    observation_ids: tuple[str, ...] = ()
    request_hashes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.game_pk <= 0 or self.season <= 0:
            raise ValueError("historical game identifiers must be positive")
        if self.game_type not in INCLUDED_GAME_TYPE_SET:
            raise ValueError("historical game type is not eligible")
        if self.official_start_utc.tzinfo is None:
            raise ValueError("official_start_utc must be timezone-aware")
        if self.completed_at is not None and self.completed_at.tzinfo is None:
            raise ValueError("completed_at must be timezone-aware")
        if self.completed_at is not None and self.completed_at < self.official_start_utc:
            raise ValueError("completed_at precedes official_start_utc")
        if self.away_score < 0 or self.home_score < 0 or self.away_score == self.home_score:
            raise ValueError("historical game must have a decided non-negative score")
        if not self.away_team_name or not self.home_team_name:
            raise ValueError("historical game team names must be non-empty")

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["official_start_utc"] = self.official_start_utc.astimezone(UTC).isoformat()
        value["completed_at"] = (
            None if self.completed_at is None else self.completed_at.astimezone(UTC).isoformat()
        )
        return value


class HistoricalScheduleIngestor:
    """Fetch one hydrated schedule request per requested season or date range."""

    def __init__(
        self,
        client: ScheduleClient,
        *,
        observation_store: AppendOnlyObservationStore,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._client = client
        self._store = observation_store
        self._clock = clock or (lambda: datetime.now(UTC))

    def season(
        self, season: int, *, holdout_capability: HoldoutCapability | None = None
    ) -> tuple[HistoricalGame, ...]:
        _require_season_access((season,), holdout_capability)
        return self.range(
            start_date=date(season, 1, 1),
            end_date=date(season, 12, 31),
            season=season,
            holdout_capability=holdout_capability,
        )

    def range(
        self,
        *,
        start_date: date,
        end_date: date,
        season: int | None = None,
        holdout_capability: HoldoutCapability | None = None,
    ) -> tuple[HistoricalGame, ...]:
        if end_date < start_date:
            raise ValueError("end_date precedes start_date")
        seasons = tuple(range(start_date.year, end_date.year + 1))
        _require_season_access(seasons, holdout_capability)
        if season is not None and season not in seasons:
            raise ValueError("season is outside the requested date range")
        params = {
            "sportId": "1",
            "startDate": start_date.isoformat(),
            "endDate": end_date.isoformat(),
            "gameType": "R,F,D,L,W",
            "hydrate": "linescore",
        }
        result = self._client.fetch("schedule", params)
        observation = self._record(result)
        committed_payload = json.loads(self._store.read_body(observation))
        if not isinstance(committed_payload, Mapping):
            raise TypeError("committed schedule response root must be an object")
        games = parse_historical_schedule(
            committed_payload, observation=observation, request_hash=result.request_hash
        )
        if season is not None:
            games = tuple(game for game in games if game.season == season)
        return games

    def seasons(
        self,
        seasons: Iterable[int],
        *,
        holdout_capability: HoldoutCapability | None = None,
    ) -> tuple[HistoricalGame, ...]:
        requested = tuple(sorted(set(seasons)))
        _require_season_access(requested, holdout_capability)
        games = [
            game
            for season in requested
            for game in self.season(season, holdout_capability=holdout_capability)
        ]
        return tuple(sorted(games, key=lambda game: (game.official_start_utc, game.game_pk)))

    def _record(self, result: FetchResult) -> Observation:
        fetched_at = self._clock()
        if fetched_at.tzinfo is None:
            raise ValueError("historical ingestion clock returned a naive datetime")
        return self._store.append(
            request_key=result.request_hash,
            endpoint=result.endpoint,
            params=result.params,
            response=TransportResponse(result.status, result.headers, result.body),
            fetched_at=fetched_at,
        )


def ingest_historical_season(
    client: ScheduleClient,
    season: int,
    *,
    observation_store: AppendOnlyObservationStore,
    holdout_capability: HoldoutCapability | None = None,
) -> tuple[HistoricalGame, ...]:
    """Convenience API for an auditable, one-request season ingestion."""
    return HistoricalScheduleIngestor(client, observation_store=observation_store).season(
        season, holdout_capability=holdout_capability
    )


def parse_historical_schedule(
    payload: Mapping[str, Any],
    *,
    observation: ObservationReceipt | None = None,
    request_hash: str = "",
) -> tuple[HistoricalGame, ...]:
    """Extract only strictly final, decided, eligible games from an API payload."""
    dates = payload.get("dates")
    if not isinstance(dates, list):
        raise TypeError("schedule payload dates must be a list")
    canonical: dict[int, HistoricalGame] = {}
    for day in dates:
        if not isinstance(day, Mapping):
            raise TypeError("schedule date entry must be an object")
        day_mapping = cast(Mapping[str, object], day)
        entries = day_mapping.get("games")
        if not isinstance(entries, list):
            raise TypeError("schedule date games must be a list")
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise TypeError("schedule game entry must be an object")
            game = _parse_game(cast(Mapping[str, object], entry), observation, request_hash)
            if game is None:
                continue
            prior = canonical.get(game.game_pk)
            if prior is None:
                canonical[game.game_pk] = game
                continue
            if not _same_decided_game(prior, game):
                raise HistoricalDuplicateConflictError(
                    f"conflicting duplicate gamePk: {game.game_pk}"
                )
    return tuple(
        sorted(canonical.values(), key=lambda game: (game.official_start_utc, game.game_pk))
    )


def _parse_game(
    entry: Mapping[str, object], observation: ObservationReceipt | None, request_hash: str
) -> HistoricalGame | None:
    game_type = entry.get("gameType")
    if game_type in EXCLUDED_GAME_TYPE_SET:
        return None
    if game_type not in INCLUDED_GAME_TYPE_SET:
        raise ValueError("HISTORICAL_GAME_TYPE_UNKNOWN")
    if not _strictly_final(entry):
        return None
    linescore = entry.get("linescore")
    teams = entry.get("teams")
    if not isinstance(linescore, Mapping) or not isinstance(teams, Mapping):
        raise TypeError("final schedule game is missing hydrated linescore or teams")
    linescore_mapping = cast(Mapping[str, object], linescore)
    teams_mapping = cast(Mapping[str, object], teams)
    away, home = teams_mapping.get("away"), teams_mapping.get("home")
    linescore_teams = linescore_mapping.get("teams")
    if not isinstance(linescore_teams, Mapping):
        raise TypeError("final schedule game has malformed team scores")
    line_away, line_home = linescore_teams.get("away"), linescore_teams.get("home")
    if not all(isinstance(value, Mapping) for value in (away, home, line_away, line_home)):
        raise TypeError("final schedule game has malformed team scores")
    away_mapping = cast(Mapping[str, object], away)
    home_mapping = cast(Mapping[str, object], home)
    line_away_mapping = cast(Mapping[str, object], line_away)
    line_home_mapping = cast(Mapping[str, object], line_home)
    start = _parse_utc(entry.get("gameDate"))
    season = _positive_int(entry.get("season"), "season")
    away_score = _score(line_away_mapping)
    home_score = _score(line_home_mapping)
    if away_score == home_score:
        return None
    result = HistoricalGame(
        game_pk=_positive_int(entry.get("gamePk"), "gamePk"),
        official_start_utc=start,
        completed_at=_completion_at(entry),
        season=season,
        game_type=str(game_type),
        away_team_id=_team_id(away_mapping, "away"),
        away_team_name=_team_name(away_mapping, "away"),
        home_team_id=_team_id(home_mapping, "home"),
        home_team_name=_team_name(home_mapping, "home"),
        away_score=away_score,
        home_score=home_score,
        observation_ids=() if observation is None else (observation.observation_id,),
        request_hashes=() if not request_hash else (request_hash,),
    )
    return result


def _same_decided_game(left: HistoricalGame, right: HistoricalGame) -> bool:
    return (
        left.game_pk == right.game_pk
        and left.official_start_utc == right.official_start_utc
        and left.completed_at == right.completed_at
        and left.season == right.season
        and left.game_type == right.game_type
        and left.away_team_id == right.away_team_id
        and left.away_team_name == right.away_team_name
        and left.home_team_id == right.home_team_id
        and left.home_team_name == right.home_team_name
        and left.away_score == right.away_score
        and left.home_score == right.home_score
        and left.observation_ids == right.observation_ids
        and left.request_hashes == right.request_hashes
    )


def _strictly_final(entry: Mapping[str, object]) -> bool:
    status = entry.get("status")
    if not isinstance(status, Mapping) or status.get("abstractGameState") != "Final":
        return False
    return status.get("detailedState") == "Final" and status.get("codedGameState") == "F"


def _parse_utc(value: object) -> datetime:
    if not isinstance(value, str):
        raise TypeError("final schedule game is missing gameDate")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("gameDate must include an offset")
    return parsed.astimezone(UTC)


def _completion_at(entry: Mapping[str, object]) -> datetime | None:
    """Read only the schedule status completion timestamp, never infer one."""
    status = entry.get("status")
    if not isinstance(status, Mapping):
        return None
    value = status.get("completedAt")
    if value is None:
        return None
    return _parse_utc(value)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        parsed = _as_int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _score(value: Mapping[str, object]) -> int:
    score = value.get("runs")
    if isinstance(score, bool):
        raise TypeError("final score must be a non-negative integer")
    try:
        parsed = _as_int(score)
    except (TypeError, ValueError) as error:
        raise ValueError("final score must be a non-negative integer") from error
    if parsed < 0:
        raise ValueError("final score must be a non-negative integer")
    return parsed


def _as_int(value: object) -> int:
    if isinstance(value, float):
        raise TypeError("float values are not integer-compatible")
    if isinstance(value, (str, bytes, bytearray)):
        return int(value)
    if isinstance(value, SupportsIndex):
        return int(value)
    if isinstance(value, int):
        return value
    raise TypeError("value is not integer-compatible")


def _team_id(value: Mapping[str, object], side: str) -> int:
    team = cast(Mapping[str, object], value.get("team", {}))
    return _positive_int(team.get("id"), f"{side} team id")


def _team_name(value: Mapping[str, object], side: str) -> str:
    team = value.get("team")
    name = team.get("name") if isinstance(team, Mapping) else None
    if not isinstance(name, str) or not name:
        raise ValueError(f"{side} team name is required")
    return name


def _require_season_access(seasons: Iterable[int], capability: HoldoutCapability | None) -> None:
    values = tuple(seasons)
    if not values:
        raise ValueError("at least one season is required")
    if any(season <= 0 for season in values):
        raise ValueError("season must be positive")
    if 2025 in values and (capability is None or capability.season != 2025):
        raise PermissionError("2025 historical schedule access requires a holdout capability")
