"""Strict, deterministic configuration loading and hashing."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .contracts import EXCLUDED_GAME_TYPES, INCLUDED_GAME_TYPES
from .errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class RetryConfig:
    max_retries: int = 3
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ConfigurationError("retry.max_retries must be non-negative")
        if self.timeout_seconds <= 0:
            raise ConfigurationError("retry.timeout_seconds must be positive")


@dataclass(frozen=True, slots=True)
class ApiConfig:
    base_url: str = "https://statsapi.mlb.com/api"
    sport_id: int = 1
    retry: RetryConfig = field(default_factory=RetryConfig)

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        loopback_http = (
            parsed.scheme == "http"
            and parsed.hostname in {"127.0.0.1", "::1", "localhost"}
            and parsed.username is None
            and parsed.password is None
        )
        if parsed.scheme != "https" and not loopback_http:
            raise ConfigurationError("api.base_url must use HTTPS or explicit loopback HTTP")
        if self.sport_id != 1:
            raise ConfigurationError("api.sport_id must be 1 for MLB")


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    canonical_timezone: str = "America/New_York"
    schema_version: int = 1

    def __post_init__(self) -> None:
        try:
            ZoneInfo(self.canonical_timezone)
        except ZoneInfoNotFoundError as exc:
            raise ConfigurationError(
                "features.canonical_timezone must be a valid IANA timezone"
            ) from exc
        if self.schema_version < 1:
            raise ConfigurationError("features.schema_version must be positive")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    random_state: int = 20260724
    epsilon: float = 1e-15

    def __post_init__(self) -> None:
        if not 0.0 < self.epsilon < 0.5:
            raise ConfigurationError("model.epsilon must be between 0 and 0.5")


@dataclass(frozen=True, slots=True)
class PredictorConfig:
    api: ApiConfig = field(default_factory=ApiConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    holdout_season: int = 2025
    included_game_types: tuple[str, ...] = INCLUDED_GAME_TYPES
    excluded_game_types: tuple[str, ...] = EXCLUDED_GAME_TYPES

    def __post_init__(self) -> None:
        if self.holdout_season != 2025:
            raise ConfigurationError("holdout_season is fixed at 2025")
        if self.included_game_types != INCLUDED_GAME_TYPES:
            raise ConfigurationError("included_game_types must be exactly R,F,D,L,W")
        if self.excluded_game_types != EXCLUDED_GAME_TYPES:
            raise ConfigurationError("excluded_game_types must be exactly S,E,A")

    @property
    def sha256(self) -> str:
        return config_hash(self)


Config = PredictorConfig


def canonical_json(value: Any) -> bytes:
    """Return canonical finite JSON bytes suitable for a stable SHA-256 receipt."""
    _reject_non_finite(value)
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def config_hash(config: PredictorConfig) -> str:
    return sha256(canonical_json(asdict(config))).hexdigest()


def load_config(path: str | Path) -> PredictorConfig:
    """Load a TOML file, rejecting unknown keys and values of the wrong type."""
    source = Path(path)
    try:
        with source.open("rb") as handle:
            raw = tomllib.load(handle)
    except OSError as exc:
        raise ConfigurationError(f"cannot read configuration: {source}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"invalid TOML configuration: {source}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError("configuration root must be a table")
    _require_keys(raw, {"api", "features", "model", "holdout_season"}, "root")

    api_raw = _table(raw.get("api", {}), "api")
    _require_keys(api_raw, {"base_url", "sport_id", "retry"}, "api")
    retry_raw = _table(api_raw.get("retry", {}), "api.retry")
    _require_keys(retry_raw, {"max_retries", "timeout_seconds"}, "api.retry")
    features_raw = _table(raw.get("features", {}), "features")
    _require_keys(features_raw, {"canonical_timezone", "schema_version"}, "features")
    model_raw = _table(raw.get("model", {}), "model")
    _require_keys(model_raw, {"random_state", "epsilon"}, "model")

    retry = RetryConfig(
        max_retries=_integer(retry_raw.get("max_retries", 3), "api.retry.max_retries"),
        timeout_seconds=_number(
            retry_raw.get("timeout_seconds", 30.0), "api.retry.timeout_seconds"
        ),
    )
    api = ApiConfig(
        base_url=_string(api_raw.get("base_url", "https://statsapi.mlb.com/api"), "api.base_url"),
        sport_id=_integer(api_raw.get("sport_id", 1), "api.sport_id"),
        retry=retry,
    )
    features = FeatureConfig(
        canonical_timezone=_string(
            features_raw.get("canonical_timezone", "America/New_York"),
            "features.canonical_timezone",
        ),
        schema_version=_integer(features_raw.get("schema_version", 1), "features.schema_version"),
    )
    model = ModelConfig(
        random_state=_integer(model_raw.get("random_state", 20260724), "model.random_state"),
        epsilon=_number(model_raw.get("epsilon", 1e-15), "model.epsilon"),
    )
    return PredictorConfig(
        api=api,
        features=features,
        model=model,
        holdout_season=_integer(raw.get("holdout_season", 2025), "holdout_season"),
    )


def _table(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name} must be a table")
    return value


def _require_keys(values: Mapping[str, object], allowed: set[str], name: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ConfigurationError(f"unknown {name} configuration key: {unknown[0]}")


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigurationError(f"{name} must be a string")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    return float(value)


def _reject_non_finite(value: Any) -> None:
    if isinstance(value, float) and not (float("-inf") < value < float("inf")):
        raise ConfigurationError("configuration contains a non-finite number")
    if isinstance(value, Mapping):
        for item in value.values():
            _reject_non_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_non_finite(item)
