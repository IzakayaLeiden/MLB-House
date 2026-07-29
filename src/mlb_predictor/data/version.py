"""Canonical, deterministic dataset identity functions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any


def _normalise(value: Any) -> Any:
    if is_dataclass(value):
        if isinstance(value, type):
            raise TypeError("asdict() should be called on dataclass instances")
        value = asdict(value)
    if isinstance(value, (datetime, date)):
        if isinstance(value, datetime) and value.tzinfo is None:
            raise ValueError("canonical datetimes must be timezone-aware")
        return value.isoformat()
    if isinstance(value, Enum):
        return _normalise(value.value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _normalise(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, set):
        return [_normalise(item) for item in sorted(value, key=repr)]
    if isinstance(value, bytes):
        return {"sha256": sha256(value).hexdigest(), "bytes": len(value)}
    return value


def canonical_json(value: Any) -> bytes:
    """Return the stable UTF-8 representation used by all dataset receipts."""
    return json.dumps(
        _normalise(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_hex(value: bytes | str | Any) -> str:
    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, str):
        payload = value.encode("utf-8")
    else:
        payload = canonical_json(value)
    return sha256(payload).hexdigest()


def game_type_contract_hash(included: Sequence[str], excluded: Sequence[str]) -> str:
    """Hash the sealed game-type contract without accepting an unordered input."""
    return sha256_hex({"excluded": list(excluded), "included": list(included)})


def dataset_version(
    *,
    schema_hash: str,
    population_hash: str,
    feature_hash: str,
    label_hash: str | None,
    observation_ids: Sequence[str],
    game_type_hash: str,
) -> str:
    """Return the content address for a physically separated dataset revision."""
    return sha256_hex(
        {
            "feature_hash": feature_hash,
            "game_type_hash": game_type_hash,
            "label_hash": label_hash,
            "observation_ids": list(observation_ids),
            "population_hash": population_hash,
            "schema_hash": schema_hash,
        }
    )
