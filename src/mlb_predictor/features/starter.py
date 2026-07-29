"""STARTER features and the lexical innings-to-outs parser."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mlb_predictor.features.team import ELIGIBLE_GAME_TYPES, EXCLUDED_GAME_TYPES

STARTER_SIDE_FEATURE_NAMES = (
    "starter_era_10",
    "starter_era_10_missing",
    "starter_whip_10",
    "starter_whip_10_missing",
)
STARTER_FEATURE_NAMES = tuple(
    f"{side}_{name}" for side in ("home", "away") for name in STARTER_SIDE_FEATURE_NAMES
)
_INNINGS_TOKEN = re.compile(r"^[0-9]+(?:\.[012])?$")
STARTER_IMPUTATION = (4.5, 1.0, 1.3, 1.0)
STARTER_MISSING_CODE = "STARTER_MISSING"
STARTER_INNINGS_INVALID_CODE = "STARTER_INNINGS_INVALID"


@dataclass(frozen=True, slots=True)
class StarterFeatures:
    era_10: float
    era_10_missing: float
    whip_10: float
    whip_10_missing: float
    warnings: tuple[str, ...] = ()

    def values(self) -> tuple[float, float, float, float]:
        return (self.era_10, self.era_10_missing, self.whip_10, self.whip_10_missing)


def parse_innings_to_outs(value: str | float) -> int:
    """Parse MLB's base-three innings token without floating-point arithmetic."""
    if isinstance(value, bool):
        raise TypeError("STARTER_INNINGS_INVALID")
    token = str(value)
    if not _INNINGS_TOKEN.fullmatch(token):
        raise ValueError("STARTER_INNINGS_INVALID")
    whole, dot, fraction = token.partition(".")
    return int(whole) * 3 + (int(fraction) if dot else 0)


def _value(record: Mapping[str, Any] | Any, name: str) -> Any:
    return record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)


def _required(record: Mapping[str, Any] | Any, name: str) -> Any:
    value = _value(record, name)
    if value is None:
        raise ValueError(f"STARTER_REQUIRED_FIELD_MISSING:{name}")
    return value


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("feature datetimes must be timezone-aware")
    return value.astimezone(UTC)


def build_starter_features(
    *,
    starter_id: int | str | None,
    target_start_utc: datetime,
    target_season: int,
    history: Iterable[Mapping[str, Any] | Any],
    live: bool = False,
) -> StarterFeatures:
    """Build prior-start ERA/WHIP, with the sealed fixed side-wide imputation."""
    if isinstance(target_season, bool) or not isinstance(target_season, int):
        raise TypeError("STARTER_TARGET_SEASON_INVALID")
    if starter_id is None:
        return StarterFeatures(*STARTER_IMPUTATION)
    target_start = _utc(target_start_utc)
    lower_bound = datetime(target_season - 1, 1, 1, tzinfo=UTC)
    starts: list[Mapping[str, Any] | Any] = []
    for record in history:
        start = _utc(_required(record, "official_start_utc"))
        if start < lower_bound:
            continue
        game_type = _required(record, "game_type")
        if game_type in EXCLUDED_GAME_TYPES:
            continue
        if game_type not in ELIGIBLE_GAME_TYPES:
            raise ValueError("STARTER_GAME_TYPE_UNKNOWN")
        if _required(record, "starter_id") != starter_id or _required(record, "final") is not True:
            continue
        completed = _utc(_required(record, "completed_at"))
        if start < target_start and completed < target_start:
            starts.append(record)
    starts.sort(
        key=lambda item: (_utc(_required(item, "official_start_utc")), _required(item, "game_pk"))
    )
    starts = starts[-10:]
    if len(starts) < 3:
        return StarterFeatures(*STARTER_IMPUTATION)

    outs = earned_runs = walks = hits = 0
    for record in starts:
        innings = _required(record, "innings_pitched")
        try:
            parsed_outs = parse_innings_to_outs(innings)
        except (TypeError, ValueError):
            if live:
                return StarterFeatures(*STARTER_IMPUTATION, (STARTER_INNINGS_INVALID_CODE,))
            raise
        er = _required(record, "earned_runs")
        bb = _required(record, "walks")
        h = _required(record, "hits")
        if any(isinstance(item, bool) or not isinstance(item, int) for item in (er, bb, h)):
            raise TypeError("STARTER_REQUIRED_FIELD_INVALID")
        if any(item < 0 for item in (er, bb, h)):
            raise ValueError("STARTER_REQUIRED_FIELD_INVALID")
        outs += parsed_outs
        earned_runs += er
        walks += bb
        hits += h
    if outs == 0:
        return StarterFeatures(*STARTER_IMPUTATION)
    return StarterFeatures(27.0 * earned_runs / outs, 0.0, 3.0 * (walks + hits) / outs, 0.0)
