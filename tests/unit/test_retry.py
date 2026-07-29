from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from hashlib import sha256

import pytest

from mlb_predictor.mlb.client import (
    MlbClientError,
    MlbStatsClient,
    PhysicalAttemptFinished,
    PhysicalAttemptStarted,
    RetryPolicy,
    TransportResponse,
)

SCHEDULE_BODY = b'{"dates":[]}'


class SequenceTransport:
    def __init__(self, responses: list[TransportResponse | BaseException]) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, float]] = []

    def __call__(self, url: str, timeout: float) -> TransportResponse:
        self.calls.append((url, timeout))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


def _client(
    transport: SequenceTransport,
    delays: list[float],
    *,
    retry_policy: RetryPolicy | None = None,
    attempt_observer: object | None = None,
) -> MlbStatsClient:
    return MlbStatsClient(
        transport=transport,
        sleep=delays.append,
        now=lambda: datetime(2025, 4, 1, 17, tzinfo=UTC),
        base_url="https://example.test/api/v1",
        retry_policy=retry_policy,
        attempt_observer=attempt_observer,
    )


class RecordingObserver:
    def __init__(self) -> None:
        self.events: list[PhysicalAttemptStarted | PhysicalAttemptFinished] = []

    def on_attempt_started(self, event: PhysicalAttemptStarted) -> None:
        self.events.append(event)

    def on_attempt_finished(self, event: PhysicalAttemptFinished) -> None:
        self.events.append(event)


def test_retries_first_attempt_plus_three_retries_with_exponential_backoff() -> None:
    transport = SequenceTransport([TimeoutError("slow")] * 4)
    delays: list[float] = []

    with pytest.raises(MlbClientError, match="after 4 attempts"):
        _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 4
    assert delays == [1.0, 2.0, 4.0]


def test_retry_after_header_overrides_backoff_before_success() -> None:
    transport = SequenceTransport(
        [
            TransportResponse(429, {"Retry-After": "2.5"}, b"rate limited"),
            TransportResponse(200, {"X-Request-ID": "request-1"}, SCHEDULE_BODY),
        ]
    )
    delays: list[float] = []

    result = _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert result.payload == {"dates": []}
    assert result.headers == {"x-request-id": "request-1"}
    assert result.fetched_at == datetime(2025, 4, 1, 17, tzinfo=UTC)
    assert len(transport.calls) == 2
    assert delays == [2.5]


def test_http_date_retry_after_uses_the_injected_clock() -> None:
    transport = SequenceTransport(
        [
            TransportResponse(
                429,
                {"Retry-After": "Tue, 01 Apr 2025 17:00:05 GMT"},
                b"rate limited",
            ),
            TransportResponse(200, {}, SCHEDULE_BODY),
        ]
    )
    delays: list[float] = []

    _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert delays == [5.0]


@pytest.mark.parametrize(
    ("max_retries", "backoff_seconds"),
    [(1025, 0.0), (1024, 2.0)],
)
def test_retry_policy_rejects_unbounded_attempt_or_backoff_arithmetic(
    max_retries: int, backoff_seconds: float
) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=max_retries, backoff_seconds=backoff_seconds)


def test_non_retryable_4xx_fails_without_retrying() -> None:
    transport = SequenceTransport([TransportResponse(404, {}, b"missing")])
    delays: list[float] = []

    with pytest.raises(MlbClientError, match="HTTP 404"):
        _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 1
    assert delays == []


def test_retries_5xx_before_success() -> None:
    transport = SequenceTransport(
        [
            TransportResponse(503, {}, b"unavailable"),
            TransportResponse(200, {}, SCHEDULE_BODY),
        ]
    )
    delays: list[float] = []

    result = _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert result.payload == {"dates": []}
    assert len(transport.calls) == 2
    assert delays == [1.0]


def test_retries_5xx_until_retry_budget_is_exhausted() -> None:
    transport = SequenceTransport([TransportResponse(503, {}, b"unavailable")] * 4)
    delays: list[float] = []

    with pytest.raises(MlbClientError, match="after 4 attempts"):
        _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 4
    assert delays == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("retry_after", ["not-a-delay", "-1", "inf", "1e309"])
def test_invalid_retry_after_falls_back_to_exponential_backoff(retry_after: str) -> None:
    transport = SequenceTransport(
        [
            TransportResponse(429, {"Retry-After": retry_after}, b"rate limited"),
            TransportResponse(200, {}, SCHEDULE_BODY),
        ]
    )
    delays: list[float] = []

    result = _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert result.payload == {"dates": []}
    assert len(transport.calls) == 2
    assert delays == [1.0]


@pytest.mark.parametrize("retry_after", ["not-a-delay", "-1", "inf", "1e309"])
def test_invalid_retry_after_cannot_bypass_retry_exhaustion(retry_after: str) -> None:
    transport = SequenceTransport(
        [TransportResponse(503, {"Retry-After": retry_after}, b"unavailable")] * 4
    )
    delays: list[float] = []

    with pytest.raises(MlbClientError, match="after 4 attempts"):
        _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 4
    assert delays == [1.0, 2.0, 4.0]


@pytest.mark.parametrize(
    "timeout",
    [True, False, 0, -1, float("nan"), float("inf"), float("-inf"), "1"],
)
def test_client_rejects_non_finite_non_numeric_or_boolean_timeout(timeout: object) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        MlbStatsClient(timeout=timeout)  # type: ignore[arg-type]


def test_client_binds_immutable_retry_policy_and_transport_configuration() -> None:
    policy = RetryPolicy(max_retries=0, backoff_seconds=0.25, respect_retry_after=False)
    client = MlbStatsClient(
        timeout=9.5,
        base_url="https://example.test/api/v1",
        client_version="holdout-receipt/1",
        retry_policy=policy,
    )

    assert client.base_url == "https://example.test/api/v1"
    assert client.client_version == "holdout-receipt/1"
    assert client.timeout == 9.5
    assert client.retry_policy is policy
    with pytest.raises(FrozenInstanceError):
        policy.max_retries = 1  # type: ignore[misc]


def test_zero_retry_policy_makes_exactly_one_physical_attempt() -> None:
    transport = SequenceTransport([TimeoutError("slow")])
    delays: list[float] = []

    with pytest.raises(MlbClientError, match="after 1 attempts"):
        _client(
            transport,
            delays,
            retry_policy=RetryPolicy(
                max_retries=0, backoff_seconds=12.0, respect_retry_after=False
            ),
        ).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 1
    assert delays == []


def test_observer_events_wrap_each_physical_attempt_in_order() -> None:
    transport = SequenceTransport(
        [
            TimeoutError("slow"),
            TransportResponse(200, {}, SCHEDULE_BODY),
        ]
    )
    delays: list[float] = []
    observer = RecordingObserver()

    _client(transport, delays, attempt_observer=observer).fetch("schedule", {"date": "2025-04-01"})

    started, timed_out, retried, succeeded = observer.events
    assert isinstance(started, PhysicalAttemptStarted)
    assert isinstance(timed_out, PhysicalAttemptFinished)
    assert isinstance(retried, PhysicalAttemptStarted)
    assert isinstance(succeeded, PhysicalAttemptFinished)
    assert [event.attempt for event in observer.events] == [0, 0, 1, 1]
    assert all(event.request_hash == started.request_hash for event in observer.events)
    assert all(event.logical_request_id == started.request_hash for event in observer.events)
    assert all(len(event.url_sha256) == 64 for event in observer.events)
    assert all(len(event.base_url_sha256) == 64 for event in observer.events)
    assert all(len(event.retry_policy_sha256) == 64 for event in observer.events)
    assert all(event.client_version == "mlb-predict/1" for event in observer.events)
    assert started.started_at == datetime(2025, 4, 1, 17, tzinfo=UTC)
    assert timed_out.outcome == "transport_error"
    assert timed_out.error_type == "TimeoutError"
    assert timed_out.retry_delay_seconds == 1.0
    assert timed_out.retry_reason == "transport_error"
    assert timed_out.response_sha256 is None
    assert timed_out.response_size is None
    assert succeeded.outcome == "success"
    assert succeeded.status == 200
    assert succeeded.error_type is None
    assert succeeded.response_sha256 == sha256(SCHEDULE_BODY).hexdigest()
    assert succeeded.response_size == len(SCHEDULE_BODY)
    assert succeeded.retry_delay_seconds is None
    assert succeeded.retry_reason is None
    assert len(transport.calls) == 2
    assert delays == [1.0]


def test_success_attempt_digest_and_size_bind_the_canonical_persisted_body() -> None:
    raw_body = b'{ "dates" : [] }'
    transport = SequenceTransport([TransportResponse(200, {}, raw_body)])
    observer = RecordingObserver()

    result = _client(transport, [], attempt_observer=observer).fetch(
        "schedule", {"date": "2025-04-01"}
    )

    finished = observer.events[-1]
    assert isinstance(finished, PhysicalAttemptFinished)
    assert result.body == SCHEDULE_BODY
    assert finished.response_sha256 == sha256(result.body).hexdigest()
    assert finished.response_size == len(result.body)
    assert finished.response_sha256 != sha256(raw_body).hexdigest()
    assert finished.started_at == datetime(2025, 4, 1, 17, tzinfo=UTC)
    assert finished.finished_at == datetime(2025, 4, 1, 17, tzinfo=UTC)


def test_retry_after_can_be_disabled_by_policy() -> None:
    transport = SequenceTransport(
        [
            TransportResponse(429, {"Retry-After": "2.5"}, b"rate limited"),
            TransportResponse(200, {}, SCHEDULE_BODY),
        ]
    )
    delays: list[float] = []

    _client(
        transport,
        delays,
        retry_policy=RetryPolicy(max_retries=1, backoff_seconds=3.0, respect_retry_after=False),
    ).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 2
    assert delays == [3.0]


def test_observer_failure_before_start_fails_closed_without_transport() -> None:
    class FailingObserver:
        def on_attempt_started(self, event: PhysicalAttemptStarted) -> None:
            raise RuntimeError("observer unavailable")

        def on_attempt_finished(self, event: PhysicalAttemptFinished) -> None:
            raise AssertionError("must not be called")

    transport = SequenceTransport([TransportResponse(200, {}, SCHEDULE_BODY)])

    with pytest.raises(MlbClientError, match="observer failed before transport"):
        _client(transport, [], attempt_observer=FailingObserver()).fetch(
            "schedule", {"date": "2025-04-01"}
        )

    assert transport.calls == []


def test_finished_observer_failure_fails_closed_after_one_transport_call() -> None:
    class FailingObserver:
        def on_attempt_started(self, event: PhysicalAttemptStarted) -> None:
            pass

        def on_attempt_finished(self, event: PhysicalAttemptFinished) -> None:
            raise RuntimeError("observer unavailable")

    transport = SequenceTransport([TransportResponse(200, {}, SCHEDULE_BODY)])

    with pytest.raises(MlbClientError, match="observer failed after transport"):
        _client(transport, [], attempt_observer=FailingObserver()).fetch(
            "schedule", {"date": "2025-04-01"}
        )

    assert len(transport.calls) == 1


def test_observer_event_data_excludes_url_query_response_body_and_error_text() -> None:
    secret = "do-not-record"
    transport = SequenceTransport([TimeoutError(f"network failure {secret}")])
    observer = RecordingObserver()

    with pytest.raises(MlbClientError):
        _client(
            transport,
            [],
            retry_policy=RetryPolicy(max_retries=0),
            attempt_observer=observer,
        ).fetch("schedule", {"date": "2025-04-01", "hydrate": secret})

    serialized_events = repr(observer.events)
    assert secret not in serialized_events
    assert "https://example.test" not in serialized_events
    assert "network failure" not in serialized_events


@pytest.mark.parametrize(
    "response",
    [
        TransportResponse(True, {}, SCHEDULE_BODY),
        TransportResponse("200", {}, SCHEDULE_BODY),  # type: ignore[arg-type]
        TransportResponse(200.9, {}, SCHEDULE_BODY),  # type: ignore[arg-type]
        TransportResponse(200, {1: "value"}, SCHEDULE_BODY),  # type: ignore[dict-item]
        TransportResponse(200, {"name": 1}, SCHEDULE_BODY),  # type: ignore[dict-item]
        TransportResponse(200, {}, "body"),  # type: ignore[arg-type]
    ],
)
def test_malformed_transport_response_is_rejected(response: TransportResponse) -> None:
    transport = SequenceTransport([response])

    with pytest.raises(MlbClientError, match="transport response"):
        _client(transport, []).fetch("schedule", {"date": "2025-04-01", "sportId": 1})


def test_falsey_injected_transport_and_clock_are_honored() -> None:
    class FalseyTransport:
        def __init__(self) -> None:
            self.calls = 0

        def __bool__(self) -> bool:
            return False

        def __call__(self, _url: str, _timeout: float) -> TransportResponse:
            self.calls += 1
            return TransportResponse(200, {}, SCHEDULE_BODY)

    class FalseyClock:
        def __bool__(self) -> bool:
            return False

        def __call__(self) -> datetime:
            return datetime(2025, 4, 1, 17, tzinfo=UTC)

    transport = FalseyTransport()
    result = MlbStatsClient(
        transport=transport,
        now=FalseyClock(),
        base_url="https://example.test/api/v1",
        retry_policy=RetryPolicy(max_retries=0),
    ).fetch("schedule", {"date": "2025-04-01", "sportId": 1})

    assert result.fetched_at == datetime(2025, 4, 1, 17, tzinfo=UTC)
    assert transport.calls == 1
