"""TEAM features from eligible, completed games available before first pitch."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mlb_predictor.contracts import EXCLUDED_GAME_TYPE_SET, INCLUDED_GAME_TYPE_SET

ELIGIBLE_GAME_TYPES = INCLUDED_GAME_TYPE_SET
EXCLUDED_GAME_TYPES = EXCLUDED_GAME_TYPE_SET
TEAM_SIDE_FEATURE_NAMES = (
    "team_win_pct_30",
    "team_win_pct_30_missing",
    "team_run_diff_pg_30",
    "team_run_diff_pg_30_missing",
    "team_win_pct_season",
    "team_win_pct_season_missing",
)
TEAM_ROLLING_IMPUTATION = (0.5, 1.0, 0.0, 1.0)
TEAM_SEASON_IMPUTATION = (0.5, 1.0)
TEAM_ROLLING_MISSING_CODE = "TEAM_ROLLING_MISSING"
TEAM_SEASON_MISSING_CODE = "TEAM_SEASON_MISSING"


@dataclass(frozen=True, slots=True)
class TeamFeatures:
    win_pct_30: float
    win_pct_30_missing: float
    run_diff_pg_30: float
    run_diff_pg_30_missing: float
    win_pct_season: float
    win_pct_season_missing: float

    def values(self) -> tuple[float, ...]:
        return (
            self.win_pct_30,
            self.win_pct_30_missing,
            self.run_diff_pg_30,
            self.run_diff_pg_30_missing,
            self.win_pct_season,
            self.win_pct_season_missing,
        )


def _value(record: Mapping[str, Any] | Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("feature datetimes must be timezone-aware")
    return value.astimezone(UTC)


def _required(record: Mapping[str, Any] | Any, name: str) -> Any:
    value = _value(record, name)
    if value is None:
        raise ValueError(f"TEAM_REQUIRED_FIELD_MISSING:{name}")
    return value


def _score(record: Mapping[str, Any] | Any, name: str) -> int:
    value = _required(record, name)
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"TEAM_REQUIRED_FIELD_INVALID:{name}")
        raise TypeError(f"TEAM_REQUIRED_FIELD_INVALID:{name}")
    if value < 0:
        raise ValueError(f"TEAM_REQUIRED_FIELD_INVALID:{name}")
    return value


def _is_source(record: Mapping[str, Any] | Any, team_id: int | str, target_start: datetime) -> bool:
    game_type = _required(record, "game_type")
    if game_type in EXCLUDED_GAME_TYPES:
        return False
    if game_type not in ELIGIBLE_GAME_TYPES:
        raise ValueError("TEAM_GAME_TYPE_UNKNOWN")
    if _required(record, "team_id") != team_id:
        return False
    if _required(record, "final") is not True:
        return False
    start = _utc(_required(record, "official_start_utc"))
    completed = _utc(_required(record, "completed_at"))
    # Equal scheduled starts are simultaneous and never supply one another.
    return start < target_start and completed < target_start


def build_team_features(
    *,
    team_id: int | str,
    target_start_utc: datetime,
    target_season: int,
    history: Iterable[Mapping[str, Any] | Any],
) -> TeamFeatures:
    """Build fixed TEAM values; incomplete required source data is fatal."""
    return _team_feature_selection(
        team_id=team_id,
        target_start_utc=target_start_utc,
        target_season=target_season,
        history=history,
    )[0]


def team_feature_sources(
    *,
    team_id: int | str,
    target_start_utc: datetime,
    target_season: int,
    history: Iterable[Mapping[str, Any] | Any],
) -> tuple[Mapping[str, Any] | Any, ...]:
    """Return the exact records consumed by TEAM numeric aggregates."""
    return _team_feature_selection(
        team_id=team_id,
        target_start_utc=target_start_utc,
        target_season=target_season,
        history=history,
    )[1]


def _team_feature_selection(
    *,
    team_id: int | str,
    target_start_utc: datetime,
    target_season: int,
    history: Iterable[Mapping[str, Any] | Any],
) -> tuple[TeamFeatures, tuple[Mapping[str, Any] | Any, ...]]:
    target_start = _utc(target_start_utc)
    eligible = _eligible_history(team_id, target_start, target_season, history)
    rolling = eligible[-30:]
    rolling_sources: tuple[Mapping[str, Any] | Any, ...] = ()
    if len(rolling) < 10:
        rolling_values = TEAM_ROLLING_IMPUTATION
    else:
        rolling_sources = tuple(rolling)
        wins = 0
        run_difference = 0
        for record in rolling:
            won = _required(record, "won")
            runs_scored = _score(record, "runs_scored")
            runs_allowed = _score(record, "runs_allowed")
            if not isinstance(won, bool):
                raise TypeError("TEAM_REQUIRED_FIELD_INVALID")
            wins += int(won)
            run_difference += runs_scored - runs_allowed
        count = len(rolling)
        rolling_values = (wins / count, 0.0, run_difference / count, 0.0)

    season_games = tuple(item for item in eligible if _required(item, "season") == target_season)
    season_sources: tuple[Mapping[str, Any] | Any, ...] = ()
    if len(season_games) < 10:
        season_values = TEAM_SEASON_IMPUTATION
    else:
        season_sources = season_games
        wins = 0
        for record in season_games:
            won = _required(record, "won")
            if not isinstance(won, bool):
                raise TypeError("TEAM_REQUIRED_FIELD_INVALID:won")
            wins += int(won)
        season_values = (wins / len(season_games), 0.0)

    seen: set[tuple[datetime, Any]] = set()
    sources: list[Mapping[str, Any] | Any] = []
    for record in (*rolling_sources, *season_sources):
        identity = (_utc(_required(record, "official_start_utc")), _required(record, "game_pk"))
        if identity not in seen:
            seen.add(identity)
            sources.append(record)
    return TeamFeatures(*rolling_values, *season_values), tuple(sources)


def _eligible_history(
    team_id: int | str,
    target_start: datetime,
    target_season: int,
    history: Iterable[Mapping[str, Any] | Any],
) -> list[Mapping[str, Any] | Any]:
    lower_year = target_season - 1
    eligible: list[Mapping[str, Any] | Any] = []
    for record in history:
        start = _value(record, "official_start_utc")
        if isinstance(start, datetime) and start.year < lower_year:
            continue
        if _is_source(record, team_id, target_start):
            eligible.append(record)
    eligible.sort(
        key=lambda item: (_utc(_required(item, "official_start_utc")), _required(item, "game_pk"))
    )
    return eligible
