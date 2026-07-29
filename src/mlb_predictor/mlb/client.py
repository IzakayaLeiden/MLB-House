"""Fail-closed HTTP client for the MLB Stats API."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from mlb_predictor.mlb.endpoints import build_url, canonical_json, normalize_params, request_hash


class MlbClientError(RuntimeError):
    """A request or response that cannot safely become evidence."""


class MlbSchemaError(MlbClientError):
    """A response whose endpoint envelope is not recognized."""


@dataclass(frozen=True)
class TransportResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


class Transport(Protocol):
    def __call__(self, url: str, timeout: float) -> TransportResponse: ...


@dataclass(frozen=True)
class FetchResult:
    endpoint: str
    params: dict[str, str]
    request_hash: str
    status: int
    headers: dict[str, str]
    fetched_at: datetime
    body: bytes
    payload: dict[str, Any]


class MlbStatsClient:
    """Issue only allowlisted requests, retrying transient failures at most three times."""

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] | None = None,
        base_url: str | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._timeout = timeout
        self._transport = transport or _urlopen_transport
        self._sleep = sleep
        self._now = now or (lambda: datetime.now(UTC))
        self._base_url = base_url

    def fetch(self, endpoint: str, params: Mapping[str, Any]) -> FetchResult:
        normalized = normalize_params(endpoint, params)
        url = (
            build_url(endpoint, normalized)
            if self._base_url is None
            else build_url(endpoint, normalized, self._base_url)
        )
        key = request_hash(endpoint, normalized)
        last_error: BaseException | None = None

        for attempt in range(4):
            try:
                response = self._transport(url, self._timeout)
            except (OSError, URLError, TimeoutError) as error:
                last_error = error
                if attempt == 3:
                    break
                self._sleep(2**attempt)
                continue

            status = int(response.status)
            if 200 <= status < 300:
                payload, body = _decode_endpoint_payload(endpoint, response.body)
                return FetchResult(
                    endpoint=endpoint,
                    params=normalized,
                    request_hash=key,
                    status=status,
                    headers=_canonical_headers(response.headers),
                    fetched_at=_as_utc(self._now()),
                    body=body,
                    payload=payload,
                )

            if 400 <= status < 500 and status != 429:
                raise MlbClientError(f"MLB Stats API rejected {endpoint} with HTTP {status}")
            last_error = MlbClientError(f"MLB Stats API returned HTTP {status} for {endpoint}")
            if attempt == 3:
                break
            self._sleep(_retry_delay(response.headers, attempt))

        raise MlbClientError(
            f"MLB Stats API request failed after 4 attempts: {endpoint}"
        ) from last_error


def _urlopen_transport(url: str, timeout: float) -> TransportResponse:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "mlb-predict/1"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return TransportResponse(
                response.status, dict(response.headers.items()), response.read()
            )
    except HTTPError as error:
        return TransportResponse(
            error.code, dict(error.headers.items()) if error.headers else {}, error.read()
        )


def _decode_endpoint_payload(endpoint: str, raw_body: bytes) -> tuple[dict[str, Any], bytes]:
    try:
        decoded = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MlbSchemaError(f"{endpoint} response is not UTF-8 JSON") from error
    if not isinstance(decoded, dict):
        raise MlbSchemaError(f"{endpoint} response root must be an object")
    required_root_key = {"schedule": "dates", "teams": "teams", "game_feed": "gameData"}[endpoint]
    if required_root_key not in decoded:
        raise MlbSchemaError(f"{endpoint} response is missing {required_root_key}")
    if endpoint in {"schedule", "teams"} and not isinstance(decoded[required_root_key], list):
        raise MlbSchemaError(f"{endpoint} response field {required_root_key} must be a list")
    if endpoint == "game_feed" and not isinstance(decoded["gameData"], dict):
        raise MlbSchemaError("game_feed response field gameData must be an object")
    return decoded, canonical_json(decoded)


def _retry_delay(headers: Mapping[str, str], attempt: int) -> float:
    retry_after = _header_value(headers, "retry-after")
    if retry_after:
        try:
            seconds = float(retry_after)
            if seconds >= 0:
                return seconds
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is not None:
                    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError):
                pass
    return float(2**attempt)


def _canonical_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        str(key).lower(): str(value)
        for key, value in sorted(headers.items(), key=lambda item: item[0].lower())
    }


def _header_value(headers: Mapping[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return str(value)
    return None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("clock must return a timezone-aware datetime")
    return value.astimezone(UTC)
