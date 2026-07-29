"""CONTEXT features using America/New_York calendar dates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from mlb_predictor.contracts import CANONICAL_TIMEZONE
from mlb_predictor.features.team import ELIGIBLE_GAME_TYPES, EXCLUDED_GAME_TYPES

CONTEXT_FEATURE_NAMES = (
    "home_rest_days",
    "home_rest_days_missing",
    "away_rest_days",
    "away_rest_days_missing",
    "is_doubleheader",
    "is_postseason",
)
REST_DAYS_IMPUTATION = (3.0, 1.0)
CONTEXT_DOUBLEHEADER_MISSING_CODE = "CONTEXT_DOUBLEHEADER_MISSING"


@dataclass(frozen=True, slots=True)
class ContextFeatures:
    home_rest_days: float
    home_rest_days_missing: float
    away_rest_days: float
    away_rest_days_missing: float
    is_doubleheader: float
    is_postseason: float
    warnings: tuple[str, ...] = ()

    def values(self) -> tuple[float, ...]:
        return (
            self.home_rest_days,
            self.home_rest_days_missing,
            self.away_rest_days,
            self.away_rest_days_missing,
            self.is_doubleheader,
            self.is_postseason,
        )


def _value(record: Mapping[str, Any] | Any, name: str) -> Any:
    return record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)


def _required(record: Mapping[str, Any] | Any, name: str) -> Any:
    value = _value(record, name)
    if value is None:
        raise ValueError(f"CONTEXT_REQUIRED_FIELD_MISSING:{name}")
    return value


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("feature datetimes must be timezone-aware")
    return value.astimezone(UTC)


def _eligible_prior_games(
    team_id: int | str, target_start: datetime, history: Iterable[Mapping[str, Any] | Any]
) -> list[Mapping[str, Any] | Any]:
    result: list[Mapping[str, Any] | Any] = []
    for record in history:
        game_type = _required(record, "game_type")
        if game_type in EXCLUDED_GAME_TYPES:
            continue
        if game_type not in ELIGIBLE_GAME_TYPES:
            raise ValueError("CONTEXT_GAME_TYPE_UNKNOWN")
        if _required(record, "team_id") != team_id or _required(record, "final") is not True:
            continue
        start = _utc(_required(record, "official_start_utc"))
        completed = _utc(_required(record, "completed_at"))
        if start < target_start and completed < target_start:
            result.append(record)
    return result


def rest_days(
    *, team_id: int | str, target_start_utc: datetime, history: Iterable[Mapping[str, Any] | Any]
) -> tuple[float, float]:
    target_start = _utc(target_start_utc)
    games = _eligible_prior_games(team_id, target_start, history)
    if not games:
        return REST_DAYS_IMPUTATION
    prior = max(
        games,
        key=lambda item: (_utc(_required(item, "official_start_utc")), _required(item, "game_pk")),
    )
    zone = ZoneInfo(CANONICAL_TIMEZONE)
    days = (
        target_start.astimezone(zone).date()
        - _utc(_required(prior, "official_start_utc")).astimezone(zone).date()
    ).days - 1
    return (float(max(0, min(7, days))), 0.0)


def _pair(record: Mapping[str, Any] | Any) -> frozenset[int | str]:
    return frozenset((_required(record, "home_team_id"), _required(record, "away_team_id")))


def _valid_game_number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def doubleheader_value(
    *,
    target: Mapping[str, Any] | Any,
    schedule: Iterable[Mapping[str, Any] | Any],
    live: bool = False,
) -> tuple[float, tuple[str, ...]]:
    """Return the sealed enum-first doubleheader feature and live warning."""
    explicit = _value(target, "double_header")
    if explicit is None:
        explicit = _value(target, "doubleHeader")
    if explicit is not None:
        if explicit not in {"Y", "S", "N"}:
            raise ValueError("CONTEXT_DOUBLEHEADER_INVALID")
        explicit_value = explicit in {"Y", "S"}
        siblings = _fallback_doubleheader(target, schedule)
        if siblings is not None and siblings != explicit_value:
            raise ValueError("CONTEXT_DOUBLEHEADER_CONTRADICTION")
        return (float(explicit_value), ())
    fallback = _fallback_doubleheader(target, schedule)
    if fallback is not None:
        return (float(fallback), ())
    if live:
        return (0.0, (CONTEXT_DOUBLEHEADER_MISSING_CODE,))
    raise ValueError(CONTEXT_DOUBLEHEADER_MISSING_CODE)


def _fallback_doubleheader(
    target: Mapping[str, Any] | Any, schedule: Iterable[Mapping[str, Any] | Any]
) -> bool | None:
    target_start = _utc(_required(target, "official_start_utc"))
    zone = ZoneInfo(CANONICAL_TIMEZONE)
    target_date = target_start.astimezone(zone).date()
    target_pair = _pair(target)
    games: list[Mapping[str, Any] | Any] = []
    for item in schedule:
        game_type = _required(item, "game_type")
        if game_type in EXCLUDED_GAME_TYPES:
            continue
        if game_type not in ELIGIBLE_GAME_TYPES:
            raise ValueError("CONTEXT_GAME_TYPE_UNKNOWN")
        if _pair(item) != target_pair:
            continue
        if _utc(_required(item, "official_start_utc")).astimezone(zone).date() != target_date:
            continue
        games.append(item)
    if len({_required(item, "game_pk") for item in games}) < 2:
        return None
    # The fallback is usable only when every sibling has a valid game number.
    if not all(_valid_game_number(_value(item, "game_number")) for item in games):
        return None
    return True


def build_context_features(
    *,
    target: Mapping[str, Any] | Any,
    team_history: Iterable[Mapping[str, Any] | Any],
    schedule: Iterable[Mapping[str, Any] | Any],
    live: bool = False,
) -> ContextFeatures:
    target_start = _utc(_required(target, "official_start_utc"))
    home_rest, home_missing = rest_days(
        team_id=_required(target, "home_team_id"),
        target_start_utc=target_start,
        history=team_history,
    )
    away_rest, away_missing = rest_days(
        team_id=_required(target, "away_team_id"),
        target_start_utc=target_start,
        history=team_history,
    )
    doubleheader, warnings = doubleheader_value(target=target, schedule=schedule, live=live)
    game_type = _required(target, "game_type")
    if game_type not in ELIGIBLE_GAME_TYPES:
        raise ValueError("CONTEXT_TARGET_GAME_TYPE_INVALID")
    return ContextFeatures(
        home_rest,
        home_missing,
        away_rest,
        away_missing,
        doubleheader,
        float(game_type != "R"),
        warnings,
    )
