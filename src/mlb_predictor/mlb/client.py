"""Fail-closed HTTP client for the MLB Stats API."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from math import isfinite, ldexp
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from mlb_predictor.mlb.endpoints import (
    BASE_URL,
    build_url,
    canonical_json,
    normalize_params,
    request_hash,
)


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


_MAX_RETRIES = 1024


@dataclass(frozen=True)
class RetryPolicy:
    """Immutable limits and delays for physical transport attempts."""

    max_retries: int = 3
    backoff_seconds: float = 1.0
    respect_retry_after: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_retries, int)
            or isinstance(self.max_retries, bool)
            or not 0 <= self.max_retries <= _MAX_RETRIES
        ):
            raise ValueError(f"max_retries must be an integer from 0 to {_MAX_RETRIES}")
        if (
            not isinstance(self.backoff_seconds, (int, float))
            or isinstance(self.backoff_seconds, bool)
            or not isfinite(self.backoff_seconds)
            or self.backoff_seconds < 0
        ):
            raise ValueError("backoff_seconds must be a finite non-negative number")
        if self.max_retries and self.backoff_seconds:
            try:
                maximum_delay = ldexp(self.backoff_seconds, self.max_retries - 1)
            except OverflowError as error:
                raise ValueError("retry policy produces a non-finite backoff") from error
            if not isfinite(maximum_delay):
                raise ValueError("retry policy produces a non-finite backoff")
        if not isinstance(self.respect_retry_after, bool):
            raise TypeError("respect_retry_after must be a bool")


@dataclass(frozen=True, slots=True)
class PhysicalAttemptStarted:
    """Safe metadata emitted immediately before one transport invocation."""

    endpoint: str
    request_hash: str
    logical_request_id: str
    url_sha256: str
    base_url_sha256: str
    retry_policy_sha256: str
    client_version: str
    attempt: int
    timeout: float
    started_at: datetime


@dataclass(frozen=True, slots=True)
class PhysicalAttemptFinished:
    """Safe metadata emitted after one transport invocation."""

    endpoint: str
    request_hash: str
    logical_request_id: str
    url_sha256: str
    base_url_sha256: str
    retry_policy_sha256: str
    client_version: str
    attempt: int
    timeout: float
    started_at: datetime
    finished_at: datetime
    outcome: str
    status: int | None
    error_type: str | None
    response_sha256: str | None
    response_size: int | None
    retry_delay_seconds: float | None
    retry_reason: str | None


class AttemptObserver(Protocol):
    def on_attempt_started(self, event: PhysicalAttemptStarted) -> None: ...

    def on_attempt_finished(self, event: PhysicalAttemptFinished) -> None: ...


class NoopAttemptObserver:
    def on_attempt_started(self, event: PhysicalAttemptStarted) -> None:
        pass

    def on_attempt_finished(self, event: PhysicalAttemptFinished) -> None:
        pass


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
    """Issue only allowlisted requests under an immutable retry policy."""

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] | None = None,
        base_url: str | None = None,
        client_version: str = "mlb-predict/1",
        retry_policy: RetryPolicy | None = None,
        attempt_observer: AttemptObserver | None = None,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite positive number")
        if not isinstance(client_version, str) or not client_version:
            raise ValueError("client_version must be non-empty")
        self._timeout = float(timeout)
        self._client_version = client_version
        self._base_url = BASE_URL if base_url is None else base_url
        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy")
        self._retry_policy = RetryPolicy() if retry_policy is None else retry_policy
        self._transport = (
            transport
            if transport is not None
            else lambda url, request_timeout: _urlopen_transport(
                url, request_timeout, self._client_version
            )
        )
        self._sleep = sleep
        self._now = now if now is not None else lambda: datetime.now(UTC)
        self._attempt_observer = (
            NoopAttemptObserver() if attempt_observer is None else attempt_observer
        )

    @classmethod
    def for_holdout_evidence(
        cls,
        *,
        attempt_observer: AttemptObserver,
        timeout: float = 15.0,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] | None = None,
        base_url: str | None = None,
        client_version: str = "mlb-predict/1",
        retry_policy: RetryPolicy | None = None,
    ) -> MlbStatsClient:
        """Construct a holdout client with explicit durable-attempt observation."""
        if not callable(getattr(attempt_observer, "on_attempt_started", None)) or not callable(
            getattr(attempt_observer, "on_attempt_finished", None)
        ):
            raise TypeError("holdout attempt_observer must implement AttemptObserver")
        transport = lambda url, request_timeout: _urlopen_transport(
            url, request_timeout, client_version
        )
        return cls(
            timeout=timeout,
            transport=transport,
            sleep=sleep,
            now=now,
            base_url=base_url,
            client_version=client_version,
            retry_policy=retry_policy,
            attempt_observer=attempt_observer,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client_version(self) -> str:
        return self._client_version

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def fetch(self, endpoint: str, params: Mapping[str, Any]) -> FetchResult:
        normalized = normalize_params(endpoint, params)
        url = build_url(endpoint, normalized, self._base_url)
        key = request_hash(endpoint, normalized)
        binding = {
            "logical_request_id": key,
            "url_sha256": sha256(url.encode("utf-8")).hexdigest(),
            "base_url_sha256": sha256(self._base_url.encode("utf-8")).hexdigest(),
            "retry_policy_sha256": sha256(
                canonical_json(
                    {
                        "max_retries": self._retry_policy.max_retries,
                        "backoff_seconds": self._retry_policy.backoff_seconds,
                        "respect_retry_after": self._retry_policy.respect_retry_after,
                    }
                )
            ).hexdigest(),
            "client_version": self._client_version,
        }
        last_error: BaseException | None = None

        for attempt in range(self._retry_policy.max_retries + 1):
            started_at = _as_utc(self._now())
            self._notify_started(
                PhysicalAttemptStarted(
                    endpoint=endpoint,
                    request_hash=key,
                    attempt=attempt,
                    timeout=self._timeout,
                    started_at=started_at,
                    **binding,
                )
            )

            def finished(
                *,
                outcome: str,
                status: int | None,
                error_type: str | None,
                persisted_body: bytes | None = None,
                retry_delay_seconds: float | None = None,
                retry_reason: str | None = None,
                _attempt: int = attempt,
                _started_at: datetime = started_at,
            ) -> None:
                self._notify_finished(
                    PhysicalAttemptFinished(
                        endpoint=endpoint,
                        request_hash=key,
                        attempt=_attempt,
                        timeout=self._timeout,
                        started_at=_started_at,
                        finished_at=_as_utc(self._now()),
                        outcome=outcome,
                        status=status,
                        error_type=error_type,
                        response_sha256=(
                            sha256(persisted_body).hexdigest()
                            if persisted_body is not None
                            else None
                        ),
                        response_size=(len(persisted_body) if persisted_body is not None else None),
                        retry_delay_seconds=retry_delay_seconds,
                        retry_reason=retry_reason,
                        **binding,
                    )
                )

            try:
                response = self._transport(url, self._timeout)
            except Exception as error:
                retry_delay = (
                    self._retry_backoff(attempt)
                    if isinstance(error, (OSError, URLError, TimeoutError))
                    and attempt != self._retry_policy.max_retries
                    else None
                )
                finished(
                    outcome="transport_error",
                    status=None,
                    error_type=type(error).__name__,
                    retry_delay_seconds=retry_delay,
                    retry_reason="transport_error" if retry_delay is not None else None,
                )
                if not isinstance(error, (OSError, URLError, TimeoutError)):
                    raise
                last_error = error
                if retry_delay is None:
                    break
                self._sleep(retry_delay)
                continue

            try:
                response = _validated_transport_response(response)
                status = response.status
            except MlbClientError as error:
                finished(
                    outcome="invalid_transport_response",
                    status=None,
                    error_type=type(error).__name__,
                )
                raise
            if 200 <= status < 300:
                try:
                    payload, body = _decode_endpoint_payload(endpoint, response.body)
                except MlbClientError as error:
                    finished(
                        outcome="invalid_response_body",
                        status=status,
                        error_type=type(error).__name__,
                    )
                    raise
                finished(
                    outcome="success",
                    status=status,
                    error_type=None,
                    persisted_body=body,
                )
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

            retryable = not (400 <= status < 500 and status != 429)
            retry_delay = (
                self._retry_delay(response.headers, attempt, started_at)
                if retryable and attempt != self._retry_policy.max_retries
                else None
            )
            finished(
                outcome="http_error",
                status=status,
                error_type=None,
                retry_delay_seconds=retry_delay,
                retry_reason="retryable_http_status" if retry_delay is not None else None,
            )
            if not retryable:
                raise MlbClientError(f"MLB Stats API rejected {endpoint} with HTTP {status}")
            last_error = MlbClientError(f"MLB Stats API returned HTTP {status} for {endpoint}")
            if retry_delay is None:
                break
            self._sleep(retry_delay)

        attempts = self._retry_policy.max_retries + 1
        raise MlbClientError(
            f"MLB Stats API request failed after {attempts} attempts: {endpoint}"
        ) from last_error

    def _retry_backoff(self, retry_index: int) -> float:
        return ldexp(self._retry_policy.backoff_seconds, retry_index)

    def _retry_delay(self, headers: Mapping[str, str], retry_index: int, now: datetime) -> float:
        if self._retry_policy.respect_retry_after:
            retry_after_delay = _retry_after_delay(headers, now)
            if retry_after_delay is not None:
                return retry_after_delay
        return self._retry_backoff(retry_index)

    def _notify_started(self, event: PhysicalAttemptStarted) -> None:
        try:
            self._attempt_observer.on_attempt_started(event)
        except Exception as error:
            raise MlbClientError("attempt observer failed before transport") from error

    def _notify_finished(self, event: PhysicalAttemptFinished) -> None:
        try:
            self._attempt_observer.on_attempt_finished(event)
        except Exception as error:
            raise MlbClientError("attempt observer failed after transport") from error


def _urlopen_transport(
    url: str, timeout: float, client_version: str = "mlb-predict/1"
) -> TransportResponse:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": client_version})
    try:
        with urlopen(request, timeout=timeout) as response:
            return TransportResponse(
                response.status, dict(response.headers.items()), response.read()
            )
    except HTTPError as error:
        return TransportResponse(
            error.code, dict(error.headers.items()) if error.headers else {}, error.read()
        )


def _validated_transport_response(value: object) -> TransportResponse:
    if not isinstance(value, TransportResponse):
        raise MlbSchemaError("transport response is malformed")
    status = value.status
    headers = value.headers
    body = value.body
    if (
        type(status) is not int
        or not 100 <= status <= 599
        or not isinstance(headers, Mapping)
        or type(body) is not bytes
    ):
        raise MlbSchemaError("transport response is malformed")
    return TransportResponse(status, _canonical_headers(headers), body)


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


def _retry_after_delay(headers: Mapping[str, str], now: datetime) -> float | None:
    retry_after = _header_value(headers, "retry-after")
    if retry_after:
        try:
            seconds = float(retry_after)
            if isfinite(seconds) and seconds >= 0:
                return seconds
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is not None:
                    return max(0.0, (retry_at - now).total_seconds())
            except (TypeError, ValueError):
                pass
    return None


def _canonical_headers(headers: Mapping[str, str]) -> dict[str, str]:
    canonical: dict[str, str] = {}
    for key, value in headers.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise MlbSchemaError("transport response headers are malformed")
        normalized = key.lower()
        if normalized in canonical:
            raise MlbSchemaError("transport response headers are ambiguous")
        canonical[normalized] = value
    return dict(sorted(canonical.items()))


def _header_value(headers: Mapping[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("clock must return a timezone-aware datetime")
    return value.astimezone(UTC)
