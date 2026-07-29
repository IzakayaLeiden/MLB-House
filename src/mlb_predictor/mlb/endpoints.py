"""The small, explicit allowlist for MLB Stats API requests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from typing import Any
from urllib.parse import urlencode

BASE_URL = "https://statsapi.mlb.com/api/v1"
ALLOWED_GAME_TYPES = frozenset({"R", "F", "D", "L", "W"})
EXCLUDED_GAME_TYPES = frozenset({"S", "E", "A"})


class EndpointError(ValueError):
    """Raised before an unallowlisted or malformed request is sent."""


@dataclass(frozen=True)
class EndpointSpec:
    name: str
    path_template: str
    allowed_params: frozenset[str]
    required_params: frozenset[str] = frozenset()
    path_params: frozenset[str] = frozenset()


ENDPOINTS: dict[str, EndpointSpec] = {
    "schedule": EndpointSpec(
        name="schedule",
        path_template="/schedule",
        allowed_params=frozenset(
            {"sportId", "date", "startDate", "endDate", "gameType", "hydrate"}
        ),
    ),
    "teams": EndpointSpec(
        name="teams",
        path_template="/teams",
        allowed_params=frozenset({"sportId", "season", "activeStatus", "hydrate"}),
    ),
    "game_feed": EndpointSpec(
        name="game_feed",
        path_template="/game/{gamePk}/feed/live",
        allowed_params=frozenset({"gamePk", "hydrate"}),
        required_params=frozenset({"gamePk"}),
        path_params=frozenset({"gamePk"}),
    ),
}


def canonical_json(value: Any) -> bytes:
    """Serialize JSON deterministically for hashes and on-disk evidence."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def request_hash(endpoint: str, params: Mapping[str, Any]) -> str:
    """Return the cache-only identity of a normalized request."""
    normalized = normalize_params(endpoint, params)
    return sha256(canonical_json({"endpoint": endpoint, "params": normalized})).hexdigest()


def normalize_params(endpoint: str, params: Mapping[str, Any]) -> dict[str, str]:
    """Validate and canonicalize a request without making network calls."""
    try:
        spec = ENDPOINTS[endpoint]
    except KeyError as error:
        raise EndpointError(f"endpoint is not allowlisted: {endpoint}") from error

    unexpected = set(params) - spec.allowed_params
    if unexpected:
        raise EndpointError(f"unsupported {endpoint} parameters: {sorted(unexpected)}")
    missing = spec.required_params - set(params)
    if missing:
        raise EndpointError(f"missing {endpoint} parameters: {sorted(missing)}")

    result = {key: _stringify(value) for key, value in params.items()}
    if endpoint in {"schedule", "teams"}:
        sport_id = result.setdefault("sportId", "1")
        if sport_id != "1":
            raise EndpointError("only MLB sportId=1 is supported")
    if endpoint == "schedule":
        if "date" in result and ({"startDate", "endDate"} & set(result)):
            raise EndpointError("schedule date cannot be combined with startDate or endDate")
        if "startDate" in result and "endDate" not in result:
            raise EndpointError("schedule startDate requires endDate")
        if "endDate" in result and "startDate" not in result:
            raise EndpointError("schedule endDate requires startDate")
        if not ({"date", "startDate"} & set(result)):
            raise EndpointError("schedule requires date or startDate/endDate")
        game_types = _normalize_game_types(result.get("gameType", ALLOWED_GAME_TYPES))
        result["gameType"] = ",".join(game_types)
    if endpoint == "game_feed":
        try:
            if int(result["gamePk"]) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise EndpointError("gamePk must be a positive integer") from error
    return dict(sorted(result.items()))


def build_url(endpoint: str, params: Mapping[str, Any], base_url: str = BASE_URL) -> str:
    """Build an allowlisted Stats API URL from validated parameters."""
    spec = ENDPOINTS.get(endpoint)
    if spec is None:
        raise EndpointError(f"endpoint is not allowlisted: {endpoint}")
    normalized = normalize_params(endpoint, params)
    path_values = {key: normalized.pop(key) for key in spec.path_params}
    path = spec.path_template.format(**path_values)
    query = urlencode(normalized)
    return f"{base_url.rstrip('/')}{path}" + (f"?{query}" if query else "")


def _normalize_game_types(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        values = value.split(",")
    else:
        values = list(value)
    normalized = tuple(sorted({str(item).strip().upper() for item in values if str(item).strip()}))
    if not normalized or not set(normalized) <= ALLOWED_GAME_TYPES:
        raise EndpointError(f"gameType must be a non-empty subset of {sorted(ALLOWED_GAME_TYPES)}")
    return normalized


def _stringify(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        raise EndpointError("request parameters cannot be null")
    return str(value)
