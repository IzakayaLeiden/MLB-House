"""Strict conversion of MLB Stats API payloads into canonical application records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mlb_predictor.mlb.endpoints import ALLOWED_GAME_TYPES


class SchemaError(ValueError):
    """The Stats API payload does not satisfy a required mapping contract."""


def map_schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map schedule dates to eligible canonical game records in stable order."""
    dates = _required_list(payload, "dates", "schedule")
    games: list[dict[str, Any]] = []
    for date_index, day in enumerate(dates):
        day_object = _required_mapping(day, f"schedule.dates[{date_index}]")
        for game_index, game in enumerate(
            _required_list(day_object, "games", f"schedule.dates[{date_index}]")
        ):
            game_object = _required_mapping(
                game, f"schedule.dates[{date_index}].games[{game_index}]"
            )
            game_type = _required_str(
                game_object.get("gameType"),
                f"schedule.dates[{date_index}].games[{game_index}].gameType",
            ).upper()
            if game_type in ALLOWED_GAME_TYPES:
                games.append(map_game(game_object))
    return sorted(games, key=lambda game: (game["official_start_utc"], game["game_pk"]))


def map_teams(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map MLB team records, rejecting non-MLB teams and missing display identity."""
    teams = _required_list(payload, "teams", "teams")
    mapped: list[dict[str, Any]] = []
    for index, team in enumerate(teams):
        team_object = _required_mapping(team, f"teams.teams[{index}]")
        sport = _required_mapping(team_object.get("sport"), f"teams.teams[{index}].sport")
        if _required_int(sport.get("id"), f"teams.teams[{index}].sport.id") != 1:
            continue
        mapped.append(_map_team(team_object, f"teams.teams[{index}]"))
    return sorted(mapped, key=lambda team: team["team_id"])


def map_game(game: Mapping[str, Any]) -> dict[str, Any]:
    """Map one schedule-game object and fail on every required identity omission."""
    game_pk = _required_int(game.get("gamePk"), "game.gamePk")
    game_type = _required_str(game.get("gameType"), "game.gameType").upper()
    if game_type not in ALLOWED_GAME_TYPES:
        raise SchemaError(f"game.gameType is not eligible: {game_type}")
    sport = _required_mapping(game.get("sport"), "game.sport")
    if _required_int(sport.get("id"), "game.sport.id") != 1:
        raise SchemaError("game.sport.id must be 1")
    teams = _required_mapping(game.get("teams"), "game.teams")
    home = _required_mapping(teams.get("home"), "game.teams.home")
    away = _required_mapping(teams.get("away"), "game.teams.away")
    return {
        "game_pk": game_pk,
        "official_start_utc": _required_str(game.get("gameDate"), "game.gameDate"),
        "game_type": game_type,
        "home": _map_team(
            _required_mapping(home.get("team"), "game.teams.home.team"), "game.teams.home.team"
        ),
        "away": _map_team(
            _required_mapping(away.get("team"), "game.teams.away.team"), "game.teams.away.team"
        ),
        # Status and scores are intentionally optional: schedule responses legitimately omit them.
        "abstract_game_state": _optional_str(
            _optional_mapping(game.get("status"), "game.status"), "abstractGameState"
        ),
        "detailed_state": _optional_str(
            _optional_mapping(game.get("status"), "game.status"), "detailedState"
        ),
        "home_score": _optional_int(home.get("score"), "game.teams.home.score"),
        "away_score": _optional_int(away.get("score"), "game.teams.away.score"),
        "doubleheader": _optional_str(game, "doubleHeader"),
        "game_number": _optional_int(game.get("gameNumber"), "game.gameNumber"),
    }


def _map_team(team: Mapping[str, Any], context: str) -> dict[str, Any]:
    return {
        "team_id": _required_int(team.get("id"), f"{context}.id"),
        "name": _required_str(team.get("name"), f"{context}.name"),
        "abbreviation": _optional_str(team, "abbreviation"),
    }


def _required_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaError(f"missing or invalid required object: {context}")
    return value


def _optional_mapping(value: Any, context: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise SchemaError(f"invalid optional object: {context}")
    return value


def _required_list(value: Any, key: str, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise SchemaError(f"missing or invalid required list: {context}.{key}")
    return value


def _required_str(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(f"missing or invalid required string: {context}")
    return value


def _optional_str(source: Mapping[str, Any] | None, key: str) -> str | None:
    if source is None or source.get(key) is None:
        return None
    value = source[key]
    if not isinstance(value, str):
        raise SchemaError(f"invalid optional string: {key}")
    return value


def _required_int(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise SchemaError(f"missing or invalid required integer: {context}")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise SchemaError(f"missing or invalid required integer: {context}") from error
    if str(result) != str(value):
        raise SchemaError(f"missing or invalid required integer: {context}")
    return result


def _optional_int(value: Any, context: str) -> int | None:
    if value is None:
        return None
    return _required_int(value, context)
