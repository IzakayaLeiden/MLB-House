"""Objective, append-only pre-holdout availability evidence ledger."""

from __future__ import annotations

import base64
import inspect
import json
import math
import os
import stat
import sys

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no POSIX flock module
    fcntl = None  # type: ignore[assignment]
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from numbers import Real
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Lock
from typing import Any

from mlb_predictor.contracts import EXCLUDED_GAME_TYPES, INCLUDED_GAME_TYPES
from mlb_predictor.errors import (
    LedgerRecoveryError,
    StorageCapabilityError,
    StorageContainmentError,
)

from .version import canonical_json, sha256_hex

_MAX_ROW = 16 * 1024 * 1024
_MAX_INTENT = 24 * 1024 * 1024
_HOOKS = (
    "before_parent_pin",
    "after_parent_pin",
    "before_lock_open",
    "after_lock_absent_snapshot",
    "after_lock_open",
    "before_flock",
    "after_flock",
    "before_reconcile",
    "after_reconcile",
    "before_intent_tmp_open",
    "after_intent_tmp_open",
    "before_intent_chunk_write",
    "after_intent_partial_chunk_write",
    "after_intent_full_write",
    "before_intent_tmp_fsync",
    "after_intent_tmp_fsync",
    "before_intent_replace",
    "after_intent_replace",
    "before_intent_parent_fsync",
    "after_intent_parent_fsync",
    "before_ledger_open",
    "after_ledger_absent_snapshot",
    "after_ledger_open",
    "before_ledger_chunk_write",
    "after_ledger_partial_chunk_write",
    "before_recovery_truncate",
    "after_recovery_truncate",
    "before_recovery_ledger_fsync",
    "after_recovery_ledger_fsync",
    "after_ledger_full_write",
    "before_ledger_fsync",
    "before_recovery_head_install",
    "after_ledger_fsync",
    "before_head_tmp_open",
    "after_head_tmp_open",
    "before_head_chunk_write",
    "after_head_partial_chunk_write",
    "before_recovery_head_tmp_cleanup",
    "after_recovery_head_tmp_cleanup",
    "after_head_full_write",
    "before_head_tmp_fsync",
    "after_head_tmp_fsync",
    "before_head_replace",
    "after_head_replace",
    "before_head_parent_fsync",
    "after_head_parent_fsync",
    "before_intent_unlink",
    "before_recovery_intent_unlink",
    "after_intent_unlink",
    "after_recovery_intent_unlink",
    "before_final_parent_fsync",
    "after_final_parent_fsync",
    "before_unlock",
    "after_unlock",
    "before_descriptor_close",
    "after_descriptor_close",
)
_HOOK_SET = frozenset(_HOOKS)


def _is_digest(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _is_contained_uri(uri: str) -> bool:
    posix, windows = PurePosixPath(uri), PureWindowsPath(uri)
    return (
        not posix.is_absolute()
        and not windows.is_absolute()
        and not windows.drive
        and not windows.root
        and ":" not in uri
        and ".." not in posix.parts
        and ".." not in windows.parts
    )


def _is_probability(value: object) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0 <= float(value) <= 1
    )


class AvailabilityStatus(StrEnum):
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    UNRESOLVED = "UNRESOLVED"

    @property
    def terminal(self) -> bool:
        return self in {self.ACCEPTED, self.REJECTED}


@dataclass(frozen=True, slots=True)
class AvailabilityEvidence:
    endpoint: str
    params: tuple[tuple[str, str], ...]
    request_id: str
    observation_id: str
    fetched_at: datetime
    source_available_at: datetime | None
    cutoff_utc: datetime
    evidence_uri: str
    evidence_hash: str
    evidence_type: str
    seasons: tuple[int, ...]
    expected: int | None
    observed: int | None
    completeness: float | None
    sampling: tuple[str, ...]
    counterexamples: tuple[str, ...]
    status: AvailabilityStatus
    reason: str
    adjudicator: str
    adjudicator_version: str
    adjudicated_at: datetime
    included_game_types: tuple[str, ...] = INCLUDED_GAME_TYPES
    excluded_game_types: tuple[str, ...] = EXCLUDED_GAME_TYPES

    def __post_init__(self) -> None:
        if not self.endpoint or not self.request_id or not self.observation_id:
            raise ValueError("availability evidence requires endpoint and observation identity")
        if (
            not self.evidence_type
            or not self.evidence_uri
            or not _is_contained_uri(self.evidence_uri)
        ):
            raise ValueError("availability evidence requires a contained evidence URI and type")
        if not _is_digest(self.evidence_hash):
            raise ValueError("evidence_hash must be a lowercase SHA-256 digest")
        for name, value in (
            ("fetched_at", self.fetched_at),
            ("source_available_at", self.source_available_at),
            ("cutoff_utc", self.cutoff_utc),
            ("adjudicated_at", self.adjudicated_at),
        ):
            if value is None or value.tzinfo is None:
                raise ValueError(f"{name} must be non-empty and timezone-aware")
        if (
            not self.seasons
            or len(set(self.seasons)) != len(self.seasons)
            or any(
                not isinstance(s, int) or isinstance(s, bool) or not 2014 <= s <= 2024
                for s in self.seasons
            )
        ):
            raise ValueError(
                "availability ledger accepts unique seasons only from 2014 through 2024"
            )
        if (
            self.included_game_types != INCLUDED_GAME_TYPES
            or self.excluded_game_types != EXCLUDED_GAME_TYPES
        ):
            raise ValueError("availability evidence game-type contract drift")
        if self.expected is not None and self.expected < 0:
            raise ValueError("expected count cannot be negative")
        if self.observed is not None and self.observed < 0:
            raise ValueError("observed count cannot be negative")
        if self.completeness is not None and not _is_probability(self.completeness):
            raise ValueError("completeness must be finite and in [0, 1]")
        if self.status is AvailabilityStatus.ACCEPTED and (
            self.source_available_at is None or self.source_available_at >= self.cutoff_utc
        ):
            raise ValueError("accepted evidence requires strict prior source availability")
        if self.status is AvailabilityStatus.PENDING and self.reason:
            raise ValueError("pending evidence must not claim an adjudicated reason")

    @property
    def evidence_id(self) -> str:
        return sha256_hex(asdict(self))


@dataclass(frozen=True, slots=True)
class AvailabilityGateResult:
    passed: bool
    status: AvailabilityStatus
    reason: str
    evidence_ids: tuple[str, ...]


class AvailabilityLedger:
    """Durable append-only JSONL ledger, reconciled from a write-ahead intent."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._root = self._path.parent
        self._base = self._path.name
        self._names = {
            "ledger": self._base,
            "head": f"{self._base}.head",
            "lock": f"{self._base}.lock",
            "txn": f"{self._base}.txn",
            "txn_tmp": f".{self._base}.txn.tmp",
            "head_tmp": f".{self._base}.head.tmp",
        }
        self._thread_lock = Lock()

    def _component(self, name: str) -> str:
        return f"ledger.{next(key for key, value in self._names.items() if value == name)}"

    def _hook(self, name: str) -> None:
        if name not in _HOOK_SET:
            raise ValueError(f"unknown availability ledger hook: {name}")

    @staticmethod
    def _require_capabilities() -> None:
        if os.name != "posix":
            raise StorageCapabilityError("posix")
        replace = getattr(os, "replace", None)
        required = (
            (callable(getattr(os, "open", None)), "os.open"),
            (callable(getattr(os, "close", None)), "os.close"),
            (callable(getattr(os, "fstat", None)), "os.fstat"),
            (callable(getattr(os, "stat", None)), "os.stat"),
            (hasattr(os, "O_NOFOLLOW"), "os.O_NOFOLLOW"),
            (hasattr(os, "O_DIRECTORY"), "os.O_DIRECTORY"),
            (os.open in getattr(os, "supports_dir_fd", ()), "os.open.dir_fd"),
            (os.stat in getattr(os, "supports_dir_fd", ()), "os.stat.dir_fd"),
            (os.stat in getattr(os, "supports_follow_symlinks", ()), "os.stat.follow_symlinks"),
            (os.mkdir in getattr(os, "supports_dir_fd", ()), "os.mkdir.dir_fd"),
            (os.unlink in getattr(os, "supports_dir_fd", ()), "os.unlink.dir_fd"),
            (os.listdir in getattr(os, "supports_fd", ()), "os.listdir.fd"),
            (callable(getattr(os, "read", None)), "os.read"),
            (callable(getattr(os, "write", None)), "os.write"),
            (callable(getattr(os, "fsync", None)), "os.fsync"),
            (callable(getattr(os, "ftruncate", None)), "os.ftruncate"),
            (
                callable(replace)
                and {"src_dir_fd", "dst_dir_fd"} <= inspect.signature(replace).parameters.keys(),
                "os.replace.dir_fd",
            ),
            (
                fcntl is not None
                and callable(getattr(fcntl, "flock", None))
                and hasattr(fcntl, "LOCK_EX")
                and hasattr(fcntl, "LOCK_SH")
                and hasattr(fcntl, "LOCK_UN"),
                "fcntl.flock",
            ),
        )
        for available, capability in required:
            if not available:
                raise StorageCapabilityError(capability)

    @staticmethod
    def _same(first: os.stat_result, second: os.stat_result) -> bool:
        return (first.st_dev, first.st_ino, stat.S_IFMT(first.st_mode)) == (
            second.st_dev,
            second.st_ino,
            stat.S_IFMT(second.st_mode),
        )

    @staticmethod
    def _containment(code: str, component: str) -> StorageContainmentError:
        return StorageContainmentError(code, component)

    @staticmethod
    def _snapshot_at(parent: int, name: str) -> os.stat_result:
        return os.stat(name, dir_fd=parent, follow_symlinks=False)

    def _open_directory(
        self, parent: int, name: str, component: str, *, create: bool
    ) -> tuple[int, os.stat_result]:
        try:
            before = self._snapshot_at(parent, name)
        except FileNotFoundError:
            if not create:
                raise
            try:
                os.mkdir(name, 0o700, dir_fd=parent)
            except FileExistsError as error:
                raise self._containment("STORAGE_CREATE_COLLISION", component) from error
            before = self._snapshot_at(parent, name)
        if not stat.S_ISDIR(before.st_mode):
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        except OSError as error:
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component) from error
        after = os.fstat(fd)
        if not self._same(before, after):
            os.close(fd)
            raise self._containment("STORAGE_ENTRY_CHANGED", component)
        return fd, after

    def _root_parts(self) -> tuple[bool, tuple[str, ...]]:
        path = self._root
        parts = tuple(part for part in path.parts if part not in {path.anchor, "."})
        if ".." in parts:
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", "ledger.root")
        return path.is_absolute(), parts

    @contextmanager
    def _pinned_root(self, *, create: bool):
        absolute, parts = self._root_parts()
        anchor = os.open("/" if absolute else ".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        parent = anchor
        try:
            snapshot = os.fstat(anchor)
            for part in parts:
                child, snapshot = self._open_directory(parent, part, "ledger.root", create=create)
                if parent != anchor:
                    os.close(parent)
                parent = child
            yield parent, snapshot
        finally:
            if parent != anchor:
                os.close(parent)
            os.close(anchor)

    def _check_parent(self, parent: int, expected: os.stat_result) -> None:
        if not self._same(os.fstat(parent), expected):
            raise self._containment("STORAGE_ENTRY_CHANGED", "ledger.root")
        try:
            with self._pinned_root(create=False) as (current, observed):
                if not self._same(observed, expected) or not self._same(
                    os.fstat(current), expected
                ):
                    raise self._containment("STORAGE_ENTRY_CHANGED", "ledger.root")
        except (FileNotFoundError, StorageContainmentError) as error:
            raise LedgerRecoveryError("LEDGER_STATE_AMBIGUOUS") from error

    def _open_regular(
        self,
        parent: int,
        name: str,
        flags: int,
        component: str,
        *,
        mode: int | None = None,
        absent_hook: str | None = None,
    ) -> tuple[int, os.stat_result]:
        try:
            before = self._snapshot_at(parent, name)
            if not stat.S_ISREG(before.st_mode):
                raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component)
        except FileNotFoundError:
            before = None
        if before is None:
            if not flags & os.O_CREAT:
                raise FileNotFoundError(name)
            if absent_hook is not None:
                self._hook(absent_hook)
            try:
                if mode is None:
                    fd = os.open(name, flags | os.O_EXCL | os.O_NOFOLLOW, dir_fd=parent)
                else:
                    fd = os.open(name, flags | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=parent)
            except FileExistsError as error:
                raise self._containment("STORAGE_CREATE_COLLISION", component) from error
            except OSError as error:
                raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component) from error
        else:
            if flags & os.O_EXCL:
                raise self._containment("STORAGE_CREATE_COLLISION", component)
            try:
                fd = os.open(name, (flags & ~os.O_CREAT) | os.O_NOFOLLOW, dir_fd=parent)
            except FileNotFoundError as error:
                raise self._containment("STORAGE_ENTRY_CHANGED", component) from error
            except OSError as error:
                raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component) from error
        after = os.fstat(fd)
        if not stat.S_ISREG(after.st_mode):
            os.close(fd)
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component)
        try:
            current = self._snapshot_at(parent, name)
        except OSError as error:
            os.close(fd)
            raise self._containment("STORAGE_ENTRY_CHANGED", component) from error
        if not self._same(after, current) or (before is not None and not self._same(before, after)):
            os.close(fd)
            raise self._containment("STORAGE_ENTRY_CHANGED", component)
        return fd, after

    def _check_regular_entry(
        self, parent: int, name: str, expected: os.stat_result, component: str
    ) -> None:
        try:
            current = self._snapshot_at(parent, name)
        except OSError as error:
            raise self._containment("STORAGE_ENTRY_CHANGED", component) from error
        if not stat.S_ISREG(current.st_mode):
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component)
        if not self._same(current, expected):
            raise self._containment("STORAGE_ENTRY_CHANGED", component)

    def _check_lock_entry(self, parent: int, lock: int, expected: os.stat_result) -> None:
        locked = os.fstat(lock)
        if not stat.S_ISREG(locked.st_mode):
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", "ledger.lock")
        if not self._same(locked, expected):
            raise self._containment("STORAGE_ENTRY_CHANGED", "ledger.lock")
        self._check_regular_entry(parent, self._names["lock"], expected, "ledger.lock")

    @contextmanager
    def _locked_parent(self, *, exclusive: bool):
        with self._thread_lock, self._locked_parent_unserialized(
            exclusive=exclusive
        ) as parent:
            yield parent

    @contextmanager
    def _locked_parent_unserialized(self, *, exclusive: bool):
        self._require_capabilities()
        self._hook("before_parent_pin")
        root_context = self._pinned_root(create=True)
        parent, parent_snapshot = root_context.__enter__()
        self._hook("after_parent_pin")
        lock = None
        try:
            self._check_parent(parent, parent_snapshot)
            self._hook("before_lock_open")
            lock, lock_snapshot = self._open_regular(
                parent,
                self._names["lock"],
                os.O_CREAT | os.O_RDWR,
                "ledger.lock",
                mode=0o600,
                absent_hook="after_lock_absent_snapshot",
            )
            self._hook("after_lock_open")
            self._check_parent(parent, parent_snapshot)
            self._check_lock_entry(parent, lock, lock_snapshot)
            self._hook("before_flock")
            fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            self._hook("after_flock")
            self._check_parent(parent, parent_snapshot)
            self._check_lock_entry(parent, lock, lock_snapshot)
            self._hook("before_reconcile")
            self._reconcile(parent)
            self._hook("after_reconcile")
            yield parent
        finally:
            primary_error = sys.exception()
            final_drift: StorageContainmentError | LedgerRecoveryError | None = None
            try:
                if lock is not None:
                    try:
                        self._hook("before_unlock")
                        self._check_parent(parent, parent_snapshot)
                        self._check_lock_entry(parent, lock, lock_snapshot)
                    except (StorageContainmentError, LedgerRecoveryError) as error:
                        final_drift = error
                    finally:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_UN)
                        finally:
                            try:
                                self._hook("after_unlock")
                            finally:
                                os.close(lock)
            finally:
                try:
                    self._hook("before_descriptor_close")
                finally:
                    try:
                        root_context.__exit__(None, None, None)
                    finally:
                        self._hook("after_descriptor_close")
            if final_drift is not None:
                if primary_error is not None:
                    primary_error.add_note(f"final storage drift: {final_drift}")
                else:
                    raise final_drift

    def _exists(self, parent: int, name: str) -> bool:
        try:
            entry = self._snapshot_at(parent, name)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(entry.st_mode):
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", self._component(name))
        return True

    def _read(self, parent: int, name: str, limit: int) -> bytes | None:
        try:
            fd, _ = self._open_regular(parent, name, os.O_RDONLY, self._component(name))
        except FileNotFoundError:
            return None
        try:
            chunks: list[bytes] = []
            remaining = limit + 1
            while remaining:
                chunk = os.read(fd, min(1024 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
        finally:
            os.close(fd)
        if len(data) > limit:
            raise LedgerRecoveryError("LEDGER_INTENT_INVALID")
        return data

    def _unlink(self, parent: int, name: str, *, recovery: bool = False) -> None:
        self._hook("before_recovery_intent_unlink" if recovery else "before_intent_unlink")
        try:
            entry = self._snapshot_at(parent, name)
            if not stat.S_ISREG(entry.st_mode):
                raise self._containment("STORAGE_ENTRY_TYPE_INVALID", self._component(name))
            os.unlink(name, dir_fd=parent)
        except FileNotFoundError:
            pass
        self._hook("after_recovery_intent_unlink" if recovery else "after_intent_unlink")

    def _fsync_parent(self, parent: int, *, final: bool = False) -> None:
        if final:
            self._hook("before_final_parent_fsync")
        os.fsync(parent)
        if final:
            self._hook("after_final_parent_fsync")

    def _head_bytes(self, count: int, head_hash: str) -> bytes:
        return canonical_json({"count": count, "head_hash": head_hash}) + b"\n"

    def _parse_head(self, raw: bytes | None) -> tuple[int, str | None]:
        if raw is None:
            return 0, None
        try:
            value = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED") from error
        if (
            not isinstance(value, dict)
            or set(value) != {"count", "head_hash"}
            or not isinstance(value.get("count"), int)
            or isinstance(value["count"], bool)
            or value["count"] < 1
            or not _is_digest(value.get("head_hash"))
            or raw != self._head_bytes(value["count"], value["head_hash"])
        ):
            raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED")
        return value["count"], value["head_hash"]

    def _parse_intent(self, raw: bytes) -> dict[str, Any]:
        try:
            value = json.loads(raw)
            line = base64.b64decode(value["line_b64"], validate=True)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise LedgerRecoveryError("LEDGER_INTENT_INVALID") from error
        keys = {
            "evidence_id",
            "line_b64",
            "line_length",
            "line_sha256",
            "pre_count",
            "pre_head_hash",
            "pre_size",
            "previous_hash",
            "row_hash",
            "sequence",
            "version",
        }
        ints = ("line_length", "pre_count", "pre_size", "sequence", "version")
        encoded = base64.b64encode(line).decode("ascii")
        if (
            not isinstance(value, dict)
            or set(value) != keys
            or any(not isinstance(value[k], int) or isinstance(value[k], bool) for k in ints)
            or value["version"] != 1
            or value["line_b64"] != encoded
            or value["line_length"] != len(line)
            or len(line) > _MAX_ROW
            or value["pre_count"] < 0
            or value["pre_size"] < 0
            or value["sequence"] != value["pre_count"] + 1
            or not all(_is_digest(value[k]) for k in ("line_sha256", "row_hash"))
            or value["line_sha256"] != sha256_hex(line)
            or value["pre_head_hash"] != value["previous_hash"]
            or (value["pre_count"] == 0) != (value["pre_head_hash"] is None)
            or (value["pre_count"] > 0 and not _is_digest(value["pre_head_hash"]))
            or not isinstance(value["evidence_id"], str)
            or raw != canonical_json(value) + b"\n"
        ):
            raise LedgerRecoveryError("LEDGER_INTENT_INVALID")
        try:
            row = json.loads(line)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise LedgerRecoveryError("LEDGER_INTENT_INVALID") from error
        if (
            not line.endswith(b"\n")
            or canonical_json(row) + b"\n" != line
            or not isinstance(row, dict)
            or row.get("evidence_id") != value["evidence_id"]
            or row.get("row_hash") != value["row_hash"]
            or row.get("previous_hash") != value["previous_hash"]
            or row.get("sequence") != value["sequence"]
        ):
            raise LedgerRecoveryError("LEDGER_INTENT_INVALID")
        return value

    def _install_head(
        self, parent: int, count: int, head_hash: str, *, recovery: bool = False
    ) -> None:
        if recovery:
            self._hook("before_recovery_head_install")
        self._write_atomic(
            parent,
            self._names["head_tmp"],
            self._names["head"],
            self._head_bytes(count, head_hash),
            head=True,
        )

    def _write_atomic(
        self, parent: int, temporary: str, target: str, data: bytes, *, head: bool = False
    ) -> None:
        self._hook("before_head_tmp_open" if head else "before_intent_tmp_open")
        fd, temporary_snapshot = self._open_regular(
            parent,
            temporary,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            self._component(temporary),
            mode=0o600,
        )
        self._hook("after_head_tmp_open" if head else "after_intent_tmp_open")
        try:
            self._hook("before_head_chunk_write" if head else "before_intent_chunk_write")
            written = os.write(fd, data)
            if written != len(data):
                self._hook(
                    "after_head_partial_chunk_write" if head else "after_intent_partial_chunk_write"
                )
                raise OSError("short ledger control write")
            self._hook("after_head_full_write" if head else "after_intent_full_write")
            self._hook("before_head_tmp_fsync" if head else "before_intent_tmp_fsync")
            os.fsync(fd)
            self._hook("after_head_tmp_fsync" if head else "after_intent_tmp_fsync")
            try:
                target_snapshot = self._snapshot_at(parent, target)
            except FileNotFoundError:
                target_snapshot = None
            else:
                assert target_snapshot is not None
                if not stat.S_ISREG(target_snapshot.st_mode):
                    raise self._containment("STORAGE_ENTRY_TYPE_INVALID", self._component(target))
            self._hook("before_head_replace" if head else "before_intent_replace")
            self._check_regular_entry(
                parent, temporary, temporary_snapshot, self._component(temporary)
            )
            os.replace(temporary, target, src_dir_fd=parent, dst_dir_fd=parent)
            installed = self._snapshot_at(parent, target)
            if not self._same(installed, temporary_snapshot):
                raise self._containment("STORAGE_ENTRY_CHANGED", self._component(target))
            self._hook("after_head_replace" if head else "after_intent_replace")
            self._hook("before_head_parent_fsync" if head else "before_intent_parent_fsync")
            os.fsync(parent)
            self._hook("after_head_parent_fsync" if head else "after_intent_parent_fsync")
        finally:
            os.close(fd)

    def _reconcile(self, parent: int) -> None:
        names = os.listdir(parent)
        legacy_prefix = f".{self._base}.head."
        if any(n.startswith(legacy_prefix) and n != self._names["head_tmp"] for n in names):
            raise LedgerRecoveryError("LEDGER_STATE_AMBIGUOUS")
        # Fixed orphan temps are never committed; discard them before classification.
        for key in ("txn_tmp", "head_tmp"):
            if self._exists(parent, self._names[key]):
                self._hook(
                    "before_recovery_head_tmp_cleanup"
                    if key == "head_tmp"
                    else "before_recovery_intent_unlink"
                )
                entry = self._snapshot_at(parent, self._names[key])
                if not stat.S_ISREG(entry.st_mode):
                    raise self._containment(
                        "STORAGE_ENTRY_TYPE_INVALID", self._component(self._names[key])
                    )
                os.unlink(self._names[key], dir_fd=parent)
                self._hook(
                    "after_recovery_head_tmp_cleanup"
                    if key == "head_tmp"
                    else "after_recovery_intent_unlink"
                )
        raw_intent = self._read(parent, self._names["txn"], _MAX_INTENT)
        if raw_intent is None:
            return
        intent = self._parse_intent(raw_intent)
        ledger = self._read(parent, self._names["ledger"], _MAX_INTENT + _MAX_ROW)
        ledger = ledger or b""
        pre_size = int(intent["pre_size"])
        line = base64.b64decode(str(intent["line_b64"]), validate=True)
        pre_count, pre_hash = int(intent["pre_count"]), intent["pre_head_hash"]
        head = self._parse_head(self._read(parent, self._names["head"], _MAX_INTENT))
        old_head = (pre_count, pre_hash)
        new_head = (int(intent["sequence"]), str(intent["row_hash"]))
        if len(ledger) >= pre_size:
            self._validate_prefix(ledger[:pre_size], pre_count, pre_hash)
        if len(ledger) == pre_size and head == old_head:
            self._unlink(parent, self._names["txn"], recovery=True)
            self._fsync_parent(parent, final=True)
            return
        if (
            len(ledger) > pre_size
            and ledger[pre_size:] != line
            and line.startswith(ledger[pre_size:])
            and head == old_head
        ):
            self._hook("before_recovery_truncate")
            fd, _ = self._open_regular(parent, self._names["ledger"], os.O_WRONLY, "ledger.ledger")
            try:
                os.ftruncate(fd, pre_size)
                self._hook("after_recovery_truncate")
                self._hook("before_recovery_ledger_fsync")
                os.fsync(fd)
                self._hook("after_recovery_ledger_fsync")
            finally:
                os.close(fd)
            self._unlink(parent, self._names["txn"], recovery=True)
            self._fsync_parent(parent, final=True)
            return
        if ledger[pre_size:] == line and head == old_head:
            self._install_head(parent, *new_head, recovery=True)
            self._unlink(parent, self._names["txn"], recovery=True)
            self._fsync_parent(parent, final=True)
            return
        if ledger[pre_size:] == line and head == new_head:
            self._unlink(parent, self._names["txn"], recovery=True)
            self._fsync_parent(parent, final=True)
            return
        raise LedgerRecoveryError("LEDGER_STATE_AMBIGUOUS")

    def _validate_prefix(self, raw: bytes, count: int, head_hash: object) -> None:
        if (raw and not raw.endswith(b"\n")) or (count == 0 and raw):
            raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED")
        previous: str | None = None
        rows = raw.splitlines(keepends=True)
        for sequence, line in enumerate(rows, 1):
            try:
                row = json.loads(line)
                expected = {
                    "evidence_id": row["evidence_id"],
                    "evidence": row["evidence"],
                    "previous_hash": previous,
                    "sequence": sequence,
                }
                if (
                    not isinstance(row, dict)
                    or canonical_json(row) + b"\n" != line
                    or set(row)
                    != {"evidence_id", "evidence", "previous_hash", "sequence", "row_hash"}
                    or row["previous_hash"] != previous
                    or row["row_hash"] != sha256_hex(expected)
                ):
                    raise ValueError
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED") from error
            previous = row["row_hash"]
        if len(rows) != count or previous != head_hash:
            raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED")

    def _load_records(self, parent: int) -> tuple[tuple[AvailabilityEvidence, ...], str | None]:
        expected_count, expected_head = self._parse_head(
            self._read(parent, self._names["head"], _MAX_INTENT)
        )
        raw = self._read(parent, self._names["ledger"], _MAX_INTENT + _MAX_ROW)
        if raw is None:
            if expected_count:
                raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED")
            return (), None
        if len(raw) > _MAX_INTENT + _MAX_ROW or (raw and not raw.endswith(b"\n")):
            raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED")
        records, previous = [], None
        for number, line in enumerate(raw.splitlines(keepends=True), 1):
            try:
                row = json.loads(line)
                if canonical_json(row) + b"\n" != line or set(row) != {
                    "evidence_id",
                    "evidence",
                    "previous_hash",
                    "sequence",
                    "row_hash",
                }:
                    raise ValueError
                value = row["evidence"]
                for key in ("fetched_at", "source_available_at", "cutoff_utc", "adjudicated_at"):
                    value[key] = datetime.fromisoformat(value[key])
                value["params"] = tuple(tuple(item) for item in value["params"])
                for key in (
                    "seasons",
                    "sampling",
                    "counterexamples",
                    "included_game_types",
                    "excluded_game_types",
                ):
                    value[key] = tuple(value[key])
                value["status"] = AvailabilityStatus(value["status"])
                record = AvailabilityEvidence(**value)
                expected = {
                    "evidence_id": record.evidence_id,
                    "evidence": asdict(record),
                    "previous_hash": previous,
                    "sequence": number,
                }
                if (
                    row["evidence_id"] != record.evidence_id
                    or row["previous_hash"] != previous
                    or row["sequence"] != number
                    or row["row_hash"] != sha256_hex(expected)
                ):
                    raise ValueError
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED") from error
            records.append(record)
            previous = row["row_hash"]
        if len(records) != expected_count or previous != expected_head:
            raise LedgerRecoveryError("LEDGER_HISTORY_TAMPERED")
        return tuple(records), previous

    def append(self, evidence: AvailabilityEvidence) -> str:
        evidence_id = evidence.evidence_id
        with self._locked_parent(exclusive=True) as parent:
            records, previous = self._load_records(parent)
            if any(r.evidence_id == evidence_id for r in records):
                raise FileExistsError(f"evidence already appended: {evidence_id}")
            sequence = len(records) + 1
            row: dict[str, Any] = {
                "evidence_id": evidence_id,
                "evidence": asdict(evidence),
                "previous_hash": previous,
                "sequence": sequence,
            }
            row["row_hash"] = sha256_hex(row)
            line = canonical_json(row) + b"\n"
            existing = self._read(parent, self._names["ledger"], _MAX_INTENT + _MAX_ROW) or b""
            try:
                existing_snapshot = self._snapshot_at(parent, self._names["ledger"])
            except FileNotFoundError:
                existing_snapshot = None
            intent = {
                "evidence_id": evidence_id,
                "line_b64": base64.b64encode(line).decode("ascii"),
                "line_length": len(line),
                "line_sha256": sha256_hex(line),
                "pre_count": len(records),
                "pre_head_hash": previous,
                "pre_size": len(existing),
                "previous_hash": previous,
                "row_hash": row["row_hash"],
                "sequence": sequence,
                "version": 1,
            }
            self._write_atomic(
                parent, self._names["txn_tmp"], self._names["txn"], canonical_json(intent) + b"\n"
            )
            self._hook("before_ledger_open")
            if existing_snapshot is None:
                try:
                    self._snapshot_at(parent, self._names["ledger"])
                except FileNotFoundError:
                    pass
                else:
                    raise self._containment("STORAGE_ENTRY_CHANGED", "ledger.ledger")
            elif not self._same(
                self._snapshot_at(parent, self._names["ledger"]), existing_snapshot
            ):
                raise self._containment("STORAGE_ENTRY_CHANGED", "ledger.ledger")
            fd, _ = self._open_regular(
                parent,
                self._names["ledger"],
                os.O_CREAT | os.O_APPEND | os.O_WRONLY,
                "ledger.ledger",
                mode=0o600,
                absent_hook="after_ledger_absent_snapshot",
            )
            self._hook("after_ledger_open")
            try:
                self._hook("before_ledger_chunk_write")
                written = os.write(fd, line)
                if written != len(line):
                    self._hook("after_ledger_partial_chunk_write")
                    raise OSError("short ledger write")
                self._hook("after_ledger_full_write")
                self._hook("before_ledger_fsync")
                os.fsync(fd)
                self._hook("after_ledger_fsync")
            finally:
                os.close(fd)
            self._install_head(parent, sequence, row["row_hash"])
            self._unlink(parent, self._names["txn"])
            self._fsync_parent(parent, final=True)
        return evidence_id

    def records(self) -> tuple[AvailabilityEvidence, ...]:
        with self._locked_parent(exclusive=True) as parent:
            return self._load_records(parent)[0]

    def gate(
        self,
        *,
        required_types: Sequence[str],
        required_seasons: Sequence[int] | None = None,
        minimum_completeness: float = 0.995,
    ) -> AvailabilityGateResult:
        types = tuple(dict.fromkeys(required_types))
        if not types or any(not value for value in types):
            raise ValueError("at least one non-empty evidence type is required")
        if not _is_probability(minimum_completeness):
            raise ValueError("minimum completeness must be finite and in [0, 1]")
        all_records = self.records()
        if not all_records and required_seasons is None:
            return AvailabilityGateResult(
                False, AvailabilityStatus.UNRESOLVED, "missing required availability evidence", ()
            )
        seasons = (
            tuple(dict.fromkeys(required_seasons))
            if required_seasons is not None
            else tuple(sorted({s for r in all_records for s in r.seasons}))
        )
        if not seasons or any(
            not isinstance(s, int) or isinstance(s, bool) or not 2014 <= s <= 2024 for s in seasons
        ):
            raise ValueError("required seasons must be within 2014 through 2024")
        records = tuple(r for r in all_records if r.evidence_type in types)
        ids = tuple(r.evidence_id for r in records)
        if any(
            (kind, season) not in {(r.evidence_type, s) for r in records for s in r.seasons}
            for kind in types
            for season in seasons
        ):
            return AvailabilityGateResult(
                False, AvailabilityStatus.UNRESOLVED, "missing required availability evidence", ids
            )
        applicable = tuple(r for r in records if any(s in seasons for s in r.seasons))
        if any(not r.status.terminal for r in applicable):
            return AvailabilityGateResult(
                False, AvailabilityStatus.UNRESOLVED, "non-terminal availability evidence", ids
            )
        if any(r.status is not AvailabilityStatus.ACCEPTED for r in applicable):
            return AvailabilityGateResult(
                False, AvailabilityStatus.REJECTED, "required availability evidence rejected", ids
            )
        if any(r.completeness is None or r.completeness < minimum_completeness for r in applicable):
            return AvailabilityGateResult(
                False, AvailabilityStatus.REJECTED, "availability completeness below threshold", ids
            )
        return AvailabilityGateResult(True, AvailabilityStatus.ACCEPTED, "accepted", ids)
