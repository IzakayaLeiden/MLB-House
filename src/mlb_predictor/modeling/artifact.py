"""Canonical, fail-closed artifacts used by model training and runtime inference."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any


class ArtifactError(ValueError):
    """Raised when an artifact is malformed, corrupt, or has broken lineage."""


def canonical_json_bytes(value: Any) -> bytes:
    """Encode a finite JSON value deterministically.

    Python's JSON encoder emits shortest round-trip float representations and the
    separators below make the representation independent of whitespace.
    """
    _require_finite(value)
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ArtifactError("artifact is not canonical JSON") from error


def sha256_hex(value: bytes | bytearray | memoryview) -> str:
    return sha256(bytes(value)).hexdigest()


def canonical_hash(value: Any) -> str:
    return sha256_hex(canonical_json_bytes(value))


def _require_finite(value: Any) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ArtifactError("non-finite number in artifact")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArtifactError("artifact object keys must be strings")
            _require_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_finite(item)


def write_new_json(path: str | Path, value: Mapping[str, Any]) -> str:
    """Append a new immutable receipt; overwrite is always rejected."""
    target = Path(path)
    if target.exists():
        raise ArtifactError(f"immutable artifact already exists: {target}")
    payload = canonical_json_bytes(value)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(payload)
        stream.write(b"\n")
    return sha256_hex(payload)


def read_json(path: str | Path) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes()
        parsed = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError("unreadable artifact") from error
    if not isinstance(parsed, dict):
        raise ArtifactError("artifact root must be an object")
    _require_finite(parsed)
    if raw != canonical_json_bytes(parsed) + b"\n":
        raise ArtifactError("artifact is not canonical JSON with one final LF")
    return parsed


def artifact_sha256(path: str | Path) -> str:
    """Return the digest of a validated canonical artifact's exact JSON bytes."""
    document = read_json(path)
    return sha256_hex(canonical_json_bytes(document))


def read_bound_json(path: str | Path, expected_sha256: str) -> dict[str, Any]:
    """Read canonical JSON only when its exact bytes match the sealed digest."""
    _validate_sha256(expected_sha256, "artifact_sha256")
    document = read_json(path)
    if sha256_hex(canonical_json_bytes(document)) != expected_sha256:
        raise ArtifactError("artifact bytes do not match sealed digest")
    return document


@dataclass(frozen=True)
class Receipt:
    state: str
    predecessor_sha256: str | None
    payload: Mapping[str, Any]
    sha256: str

    @classmethod
    def create(
        cls,
        *,
        state: str,
        predecessor_sha256: str | None,
        payload: Mapping[str, Any],
    ) -> Receipt:
        if not state:
            raise ArtifactError("receipt state is required")
        if predecessor_sha256 is not None:
            _validate_sha256(predecessor_sha256, "predecessor_sha256")
        body = {"payload": dict(payload), "predecessor_sha256": predecessor_sha256, "state": state}
        return cls(state, predecessor_sha256, dict(payload), canonical_hash(body))

    def document(self) -> dict[str, Any]:
        return {
            "payload": dict(self.payload),
            "predecessor_sha256": self.predecessor_sha256,
            "sha256": self.sha256,
            "state": self.state,
        }

    @classmethod
    def parse(cls, document: Mapping[str, Any]) -> Receipt:
        required = {"payload", "predecessor_sha256", "sha256", "state"}
        if set(document) != required or not isinstance(document["payload"], Mapping):
            raise ArtifactError("receipt schema mismatch")
        state = document["state"]
        predecessor = document["predecessor_sha256"]
        digest = document["sha256"]
        if not isinstance(state, str) or not isinstance(digest, str):
            raise ArtifactError("receipt schema mismatch")
        if predecessor is not None and not isinstance(predecessor, str):
            raise ArtifactError("receipt schema mismatch")
        _validate_sha256(digest, "sha256")
        if predecessor is not None:
            _validate_sha256(predecessor, "predecessor_sha256")
        expected = canonical_hash(
            {
                "payload": dict(document["payload"]),
                "predecessor_sha256": predecessor,
                "state": state,
            }
        )
        if digest != expected:
            raise ArtifactError("receipt hash mismatch")
        return cls(state, predecessor, dict(document["payload"]), digest)


def _validate_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ArtifactError(f"invalid {name}")


def require_fields(document: Mapping[str, Any], fields: Sequence[str]) -> None:
    missing = [field for field in fields if field not in document]
    if missing:
        raise ArtifactError("artifact missing required fields: " + ", ".join(missing))
