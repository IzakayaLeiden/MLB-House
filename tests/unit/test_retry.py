from datetime import UTC, datetime

import pytest

from mlb_predictor.mlb.client import MlbClientError, MlbStatsClient, TransportResponse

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


def _client(transport: SequenceTransport, delays: list[float]) -> MlbStatsClient:
    return MlbStatsClient(
        transport=transport,
        sleep=delays.append,
        now=lambda: datetime(2025, 4, 1, 17, tzinfo=UTC),
        base_url="https://example.test/api/v1",
    )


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


def test_non_retryable_4xx_fails_without_retrying() -> None:
    transport = SequenceTransport([TransportResponse(404, {}, b"missing")])
    delays: list[float] = []

    with pytest.raises(MlbClientError, match="HTTP 404"):
        _client(transport, delays).fetch("schedule", {"date": "2025-04-01"})

    assert len(transport.calls) == 1
    assert delays == []
