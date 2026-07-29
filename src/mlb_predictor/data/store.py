"""Append-only evidence storage, deliberately separate from request-cache entries."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from mlb_predictor.mlb.endpoints import canonical_json, normalize_params, request_hash


class ObservationStoreError(RuntimeError):
    """An immutable evidence path already contains different bytes."""


@dataclass(frozen=True)
class Observation:
    request_hash: str
    observation_id: str
    fetched_at: datetime
    status: int
    content_hash: str
    content_path: Path
    index_path: Path


class ObservationStore:
    """Persist canonical JSON responses as immutable observations and metadata receipts."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.observations_root = self.root / "observations"
        self.request_cache_root = self.root / "request-cache"
        self.index_root = self.root / "observation-index"

    def append(
        self,
        *,
        endpoint: str,
        params: Mapping[str, Any],
        status: int,
        headers: Mapping[str, str],
        payload: Any,
        fetched_at: datetime | None = None,
        source_available_at: datetime | None = None,
    ) -> Observation:
        """Append one fetch receipt; an identical crash resume returns the same receipt."""
        if not 200 <= status < 300:
            raise ValueError("only successful HTTP responses may be observations")
        fetched = _as_utc(fetched_at or datetime.now(UTC))
        source_available = _as_utc(source_available_at) if source_available_at is not None else None
        normalized = normalize_params(endpoint, params)
        key = request_hash(endpoint, normalized)
        content = _canonical_payload(payload)
        content_hash = sha256(content).hexdigest()
        fetched_ns = _epoch_nanoseconds(fetched)
        observation_id = sha256(
            f"{key}{fetched_ns}{status}{content_hash}".encode("ascii")
        ).hexdigest()
        content_path = self.observations_root / key / f"{fetched_ns}-{content_hash}.json"
        index_path = self.index_root / f"{observation_id}.json"

        _write_immutable(content_path, content)
        self.cache_response(request_hash_value=key, content_hash=content_hash, content=content)
        metadata = {
            "content_hash": content_hash,
            "content_uri": content_path.relative_to(self.root).as_posix(),
            "endpoint": endpoint,
            "fetched_at": fetched.isoformat(),
            "fetched_at_ns": fetched_ns,
            "headers": _canonical_headers(headers),
            "observation_id": observation_id,
            "params": normalized,
            "request_hash": key,
            "source_available_at": source_available.isoformat() if source_available else None,
            "status": status,
        }
        _write_immutable(index_path, canonical_json(metadata))
        return Observation(
            key, observation_id, fetched, status, content_hash, content_path, index_path
        )

    def cache_response(self, *, request_hash_value: str, content_hash: str, content: bytes) -> Path:
        """Write a deduplicated request-cache blob without sharing observation paths."""
        path = self.request_cache_root / request_hash_value / f"{content_hash}.json"
        _write_immutable(path, content)
        return path


def _canonical_payload(payload: Any) -> bytes:
    if isinstance(payload, bytes):
        try:
            payload = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("observation payload must be UTF-8 JSON") from error
    if not isinstance(payload, (dict, list)):
        raise TypeError("observation payload must be a JSON object or array")
    return canonical_json(payload)


def _write_immutable(path: Path, content: bytes) -> None:
    """Atomically create *path*, never replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ObservationStoreError(f"immutable path collision: {path}")
        finally:
            temporary_path.unlink(missing_ok=True)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _canonical_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        str(key).lower(): str(value)
        for key, value in sorted(headers.items(), key=lambda item: item[0].lower())
    }


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(UTC)


def _epoch_nanoseconds(value: datetime) -> int:
    utc_value = value.astimezone(UTC)
    seconds = (utc_value - datetime(1970, 1, 1, tzinfo=UTC)).days * 86_400
    seconds += (utc_value - datetime(1970, 1, 1, tzinfo=UTC)).seconds
    return seconds * 1_000_000_000 + utc_value.microsecond * 1_000
