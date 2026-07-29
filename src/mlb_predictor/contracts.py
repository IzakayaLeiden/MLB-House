"""Immutable domain contracts shared by acquisition, training, and prediction."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from types import MappingProxyType
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .errors import (
    ContractViolationError,
    GameTypeError,
    PopulationFeatureBoundaryError,
    TimestampError,
)

INCLUDED_GAME_TYPES: tuple[str, ...] = ("R", "F", "D", "L", "W")
EXCLUDED_GAME_TYPES: tuple[str, ...] = ("S", "E", "A")
INCLUDED_GAME_TYPE_SET: frozenset[str] = frozenset(INCLUDED_GAME_TYPES)
EXCLUDED_GAME_TYPE_SET: frozenset[str] = frozenset(EXCLUDED_GAME_TYPES)
CANONICAL_TIMEZONE = "America/New_York"
PROBABILITY_TOLERANCE = 1e-12


class GameStatus(StrEnum):
    PREVIEW = "Preview"
    LIVE = "Live"
    FINAL = "Final"
    CANCELLED = "Cancelled"
    POSTPONED = "Postponed"
    SUSPENDED = "Suspended"
    TBD = "TBD"
    OUTSIDE_RESCHEDULED_DATE = "OutsideRescheduledDate"


class WarningCode(StrEnum):
    CACHED_PREGAME = "CACHED_PREGAME"
    CONTEXT_DOUBLEHEADER_MISSING = "CONTEXT_DOUBLEHEADER_MISSING"
    GAME_CANCELLED = "GAME_CANCELLED"
    GAME_POSTPONED = "GAME_POSTPONED"
    HOLDOUT_COVERAGE_FAILED = "HOLDOUT_COVERAGE_FAILED"
    HOLDOUT_SCHEMA_MISMATCH = "HOLDOUT_SCHEMA_MISMATCH"
    NO_GAMES = "NO_GAMES"
    OUTSIDE_RESCHEDULED_DATE = "OUTSIDE_RESCHEDULED_DATE"
    SCHEDULE_CHANGED = "SCHEDULE_CHANGED"
    STARTER_INNINGS_INVALID = "STARTER_INNINGS_INVALID"
    START_TIME_TBD = "START_TIME_TBD"
    SYSTEM_TIMEZONE_ENV_INVALID = "SYSTEM_TIMEZONE_ENV_INVALID"
    SYSTEM_TIMEZONE_FALLBACK_UTC = "SYSTEM_TIMEZONE_FALLBACK_UTC"
    UNAVAILABLE_AFTER_START = "UNAVAILABLE_AFTER_START"


@dataclass(frozen=True, slots=True)
class PopulationRequest:
    """A current display/routing query; it is never feature lineage."""

    local_date: date
    zone: str
    sport_id: int = 1
    game_types: tuple[str, ...] = INCLUDED_GAME_TYPES

    def __post_init__(self) -> None:
        _validate_zone(self.zone)
        if self.sport_id != 1:
            raise ContractViolationError("population sport_id must be 1")
        _validate_included_game_types(self.game_types)


@dataclass(frozen=True, slots=True)
class PopulationGame:
    game_pk: int
    official_start_utc: datetime | None
    game_type: str
    status: GameStatus
    away_team: str
    home_team: str
    game_date: date
    game_number: int | None = None
    doubleheader: str | None = None

    def __post_init__(self) -> None:
        _validate_game_pk(self.game_pk)
        _validate_included_game_type(self.game_type)
        if not isinstance(self.status, GameStatus):
            raise ContractViolationError("status must be a GameStatus")
        if self.official_start_utc is not None:
            _require_utc(self.official_start_utc, "official_start_utc")
        if not self.away_team or not self.home_team:
            raise ContractViolationError("population teams must be non-empty")
        if self.game_number is not None and self.game_number < 1:
            raise ContractViolationError("game_number must be positive")
        if self.doubleheader is not None and self.doubleheader not in {"Y", "S", "N"}:
            raise ContractViolationError("doubleheader must be Y, S, N, or absent")


@dataclass(frozen=True, slots=True)
class PopulationSnapshot:
    """Latest population metadata, structurally separate from feature evidence."""

    snapshot_id: str
    zone: str
    local_date: date
    observed_at: datetime
    expected_game_pks: tuple[int, ...]
    games: tuple[PopulationGame, ...]
    observation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.snapshot_id:
            raise ContractViolationError("population snapshot_id must be non-empty")
        _validate_zone(self.zone)
        _require_utc(self.observed_at, "observed_at")
        _validate_identifiers(self.expected_game_pks, "expected_game_pks", _validate_game_pk)
        _validate_identifiers(self.observation_ids, "observation_ids", _validate_nonempty_string)
        game_pks = tuple(game.game_pk for game in self.games)
        if game_pks != self.expected_game_pks:
            raise ContractViolationError(
                "population games must exactly match expected_game_pks order"
            )


@dataclass(frozen=True, slots=True)
class FeatureRequest:
    """A strict pregame feature request with an explicit UTC cutoff."""

    game_pk: int
    official_start_utc: datetime
    canonical_timezone: str = CANONICAL_TIMEZONE
    schema_hash: str = ""

    def __post_init__(self) -> None:
        _validate_game_pk(self.game_pk)
        _require_utc(self.official_start_utc, "official_start_utc")
        if self.canonical_timezone != CANONICAL_TIMEZONE:
            raise ContractViolationError("canonical_timezone must be America/New_York")
        if not self.schema_hash:
            raise ContractViolationError("schema_hash must be non-empty")


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    """Only pregame evidence permitted to enter a model vector."""

    values: tuple[float, ...]
    order: tuple[str, ...]
    feature_observation_ids: tuple[str, ...]
    max_available_at: datetime
    missing_codes: tuple[str, ...] = ()
    imputation_sources: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.values or len(self.values) != len(self.order):
            raise ContractViolationError(
                "feature values and order must be non-empty and equal length"
            )
        if len(set(self.order)) != len(self.order) or any(not name for name in self.order):
            raise ContractViolationError("feature order must contain unique non-empty names")
        if any(not _is_finite_number(value) for value in self.values):
            raise ContractViolationError("feature values must be finite numbers")
        _require_utc(self.max_available_at, "max_available_at")
        _validate_identifiers(
            self.feature_observation_ids, "feature_observation_ids", _validate_nonempty_string
        )
        _validate_identifiers(self.missing_codes, "missing_codes", _validate_nonempty_string)
        sources = dict(self.imputation_sources)
        if any(
            not isinstance(key, str) or not key or not isinstance(value, str) or not value
            for key, value in sources.items()
        ):
            raise ContractViolationError(
                "imputation_sources must map non-empty strings to non-empty strings"
            )
        object.__setattr__(self, "values", tuple(float(value) for value in self.values))
        object.__setattr__(self, "imputation_sources", MappingProxyType(sources))

    def require_before(self, cutoff_utc: datetime) -> None:
        _require_utc(cutoff_utc, "cutoff_utc")
        if self.max_available_at >= cutoff_utc:
            raise TimestampError("feature evidence must be available before official_start_utc")

    def reject_population_lineage(self, population_snapshot_id: str | None) -> None:
        if population_snapshot_id is not None:
            raise PopulationFeatureBoundaryError(
                "population snapshot IDs cannot enter feature lineage"
            )


@dataclass(frozen=True, slots=True)
class ModelRow:
    """One eligible, labelled training or evaluation row."""

    game_pk: int
    official_start_utc: datetime
    game_type: str
    feature_request: FeatureRequest
    feature_snapshot: FeatureSnapshot
    home_won: bool

    def __post_init__(self) -> None:
        _validate_game_pk(self.game_pk)
        _validate_included_game_type(self.game_type)
        _require_utc(self.official_start_utc, "official_start_utc")
        if not isinstance(self.home_won, bool):
            raise ContractViolationError("home_won must be a boolean")
        if self.feature_request.game_pk != self.game_pk:
            raise ContractViolationError("model row game_pk must match feature request")
        if self.feature_request.official_start_utc != self.official_start_utc:
            raise ContractViolationError("model row start must match feature request")
        self.feature_snapshot.require_before(self.official_start_utc)


@dataclass(frozen=True, slots=True)
class PredictionRow:
    """A presentation-ready eligible game result with complementary probabilities."""

    game_pk: int
    official_start_utc: datetime | None
    away_team: str
    home_team: str
    away_win_probability: float | None
    home_win_probability: float | None
    predicted_winner: str | None
    warnings: tuple[WarningCode, ...]
    model_version: str | None
    status: GameStatus

    def __post_init__(self) -> None:
        _validate_game_pk(self.game_pk)
        if not isinstance(self.status, GameStatus):
            raise ContractViolationError("status must be a GameStatus")
        if self.official_start_utc is not None:
            _require_utc(self.official_start_utc, "official_start_utc")
        if not self.away_team or not self.home_team:
            raise ContractViolationError("prediction teams must be non-empty")
        _validate_probabilities(self.away_win_probability, self.home_win_probability)
        if self.home_win_probability is None:
            if self.predicted_winner is not None or self.model_version is not None:
                raise ContractViolationError(
                    "unavailable predictions require unavailable winner and model version"
                )
        else:
            expected_winner = self.home_team if self.home_win_probability >= 0.5 else self.away_team
            if self.predicted_winner != expected_winner:
                raise ContractViolationError("predicted_winner must match home-win probability")
            if not self.model_version:
                raise ContractViolationError("available predictions require a model version")
        if any(not isinstance(warning, WarningCode) for warning in self.warnings):
            raise ContractViolationError("prediction warnings must be WarningCode values")
        if len(set(self.warnings)) != len(self.warnings):
            raise ContractViolationError("prediction warnings must not repeat")


def validate_home_win_probability(home_win_probability: float) -> tuple[float, float]:
    home = _probability(home_win_probability, "home-win probability")
    return 1.0 - home, home


def validate_win_probabilities(
    away_win_probability: float | None, home_win_probability: float | None
) -> tuple[float, float] | None:
    if (away_win_probability is None) != (home_win_probability is None):
        raise ContractViolationError(
            "away and home probabilities must both be available or unavailable"
        )
    if home_win_probability is None:
        return None
    expected_away, home = validate_home_win_probability(home_win_probability)
    away = _probability(away_win_probability, "away-win probability")
    if abs(away - expected_away) > PROBABILITY_TOLERANCE:
        raise ContractViolationError("away and home probabilities must sum to one")
    return away, home


def _validate_probabilities(away: float | None, home: float | None) -> None:
    validate_win_probabilities(away, home)


def _probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractViolationError(f"{name} must be numeric")
    try:
        probability = float(value)
    except OverflowError as error:
        raise ContractViolationError(f"{name} must be finite and within [0, 1]") from error
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ContractViolationError(f"{name} must be finite and within [0, 1]")
    return probability


def _validate_game_pk(game_pk: int) -> None:
    if isinstance(game_pk, bool) or not isinstance(game_pk, int) or game_pk <= 0:
        raise ContractViolationError("game_pk must be a positive integer")


def _validate_included_game_type(game_type: str) -> None:
    if game_type in EXCLUDED_GAME_TYPE_SET:
        raise GameTypeError(f"excluded game type: {game_type}")
    if game_type not in INCLUDED_GAME_TYPE_SET:
        raise GameTypeError(f"unknown game type: {game_type}")


def _validate_included_game_types(game_types: tuple[str, ...]) -> None:
    if game_types != INCLUDED_GAME_TYPES:
        raise GameTypeError("game types must be exactly R,F,D,L,W in sealed order")


def _validate_zone(zone: str) -> None:
    try:
        ZoneInfo(zone)
    except ZoneInfoNotFoundError as exc:
        raise ContractViolationError("zone must be a valid IANA timezone") from exc


def _require_utc(value: datetime, name: str) -> None:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() != UTC.utcoffset(value)
        or value.tzname() != "UTC"
    ):
        raise TimestampError(f"{name} must be timezone-aware UTC")


def _validate_identifiers(values: tuple[object, ...], name: str, validator: object) -> None:
    if len(set(values)) != len(values):
        raise ContractViolationError(f"{name} must not contain duplicates")
    for value in values:
        validator(value)  # type: ignore[operator]


def _validate_nonempty_string(value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ContractViolationError("identifier must be a non-empty string")


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
