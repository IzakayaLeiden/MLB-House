"""Append-only raw MLB observation collection."""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
import inspect
import json
import os
import re
import secrets
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

from ..errors import StorageCapabilityError, StorageContainmentError
from .version import canonical_json, sha256_hex


# These deliberately small hooks make the descriptor-boundary race checks testable.
def after_obs_root_pin_before_lock_open() -> None:
    pass


def after_obs_lock_pin_before_flock() -> None:
    pass


def after_obs_lock_flock_before_yield() -> None:
    pass


def after_obs_raw_pin_before_request_open() -> None:
    pass


def after_obs_request_pin_before_leaf_open() -> None:
    pass


def after_obs_receipt_pin_before_receipt_read() -> None:
    pass


def after_obs_body_pin_before_body_read() -> None:
    pass


def before_obs_raw_enumeration() -> None:
    pass


def before_obs_index_publish() -> None:
    pass


def before_obs_root_raw_request_drift_check() -> None:
    pass


def before_obs_return() -> None:
    pass


def before_obs_body_temp_publish() -> None:
    pass


def before_obs_receipt_temp_publish() -> None:
    pass


def before_obs_index_temp_publish() -> None:
    pass


class HoldoutCollectorAuthorizer(Protocol):
    def require_read(self, *, season: int, reader: str, resource: str) -> None: ...


class MlbTransport(Protocol):
    def fetch(self, *, endpoint: str, params: Mapping[str, str]) -> TransportResponse: ...


@dataclass(frozen=True, slots=True)
class TransportResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes
    source_available_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    observation_id: str
    attempt_id: str
    request_id: str
    request_key: str
    endpoint: str
    params: tuple[tuple[str, str], ...]
    fetched_at: datetime
    status: int
    headers: tuple[tuple[str, str], ...]
    content_hash: str
    source_available_at: datetime | None
    raw_path: str


class AppendOnlyObservationStore:
    """Filesystem observation vault with immutable receipts and a rebuildable index."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def append(
        self,
        *,
        request_key: str,
        endpoint: str,
        params: Mapping[str, str],
        response: TransportResponse,
        fetched_at: datetime,
    ) -> Observation:
        expected_key = sha256_hex({"endpoint": endpoint, "params": dict(params)})
        if not _is_digest(request_key) or request_key != expected_key:
            raise ValueError("request_key must be the canonical request digest")
        if fetched_at.tzinfo is None:
            raise ValueError("fetched_at must be timezone-aware")
        if response.source_available_at is not None and response.source_available_at.tzinfo is None:
            raise ValueError("source_available_at must be timezone-aware")
        fetched_at = fetched_at.astimezone(UTC)
        headers = tuple(sorted((str(k).lower(), str(v)) for k, v in response.headers.items()))
        if len({key for key, _ in headers}) != len(headers):
            raise ValueError("response headers must not differ only by case")
        params_tuple = tuple(sorted((str(k), str(v)) for k, v in params.items()))
        source_available_at = (
            None
            if response.source_available_at is None
            else response.source_available_at.astimezone(UTC)
        )
        content_hash = sha256(response.body).hexdigest()
        with self._locked_root() as root_fd:
            raw_fd = _open_dir(root_fd, "raw", "observation.raw", create=True)
            after_obs_raw_pin_before_request_open()
            try:
                request_fd = _open_dir(raw_fd, request_key, "observation.request", create=True)
                try:
                    after_obs_request_pin_before_leaf_open()
                    attempt_id = secrets.token_hex(32)
                    observation_id = _observation_id(
                        attempt_id=attempt_id,
                        request_key=request_key,
                        endpoint=endpoint,
                        params=params_tuple,
                        fetched_at=fetched_at,
                        status=response.status,
                        headers=headers,
                        content_hash=content_hash,
                        source_available_at=source_available_at,
                    )
                    observation = Observation(
                        observation_id=observation_id,
                        attempt_id=attempt_id,
                        request_id=request_key,
                        request_key=request_key,
                        endpoint=endpoint,
                        params=params_tuple,
                        fetched_at=fetched_at,
                        status=response.status,
                        headers=headers,
                        content_hash=content_hash,
                        source_available_at=source_available_at,
                        raw_path=f"raw/{request_key}/{observation_id}.bin",
                    )
                    _write_exclusive(
                        request_fd, f"{observation_id}.bin", response.body, "observation.body"
                    )
                    _write_exclusive(
                        request_fd,
                        f"{observation_id}.json",
                        canonical_json(observation),
                        "observation.receipt",
                    )
                    self._append_index(root_fd, observation)
                    _final_drift_check(self._root, root_fd, raw_fd, request_fd, request_key)
                    before_obs_return()
                    _final_drift_check(self._root, root_fd, raw_fd, request_fd, request_key)
                    return observation
                finally:
                    os.close(request_fd)
            finally:
                os.close(raw_fd)

    def rebuild_index(self) -> None:
        """Recreate the derived index from committed receipts after interrupted writes."""
        with self._locked_root() as root_fd:
            records = self._committed_observations(root_fd)
            before_obs_index_publish()
            _replace_index(root_fd, b"".join(canonical_json(record) + b"\n" for record in records))
            _assert_root_identity(self._root, root_fd)

    def read_body(self, observation: Observation) -> bytes:
        """Return only bytes authenticated by the committed receipt."""
        with self._locked_root() as root_fd:
            raw_fd = _open_dir(root_fd, "raw", "observation.raw", create=False)
            after_obs_raw_pin_before_request_open()
            try:
                request_fd = _open_dir(
                    raw_fd, observation.request_key, "observation.request", create=False
                )
                try:
                    if (
                        observation.raw_path
                        != f"raw/{observation.request_key}/{observation.observation_id}.bin"
                    ):
                        raise RuntimeError("observation raw path is not canonical")
                    after_obs_request_pin_before_leaf_open()
                    receipt_name = f"{observation.observation_id}.json"
                    receipt_fd = _open_regular(request_fd, receipt_name, "observation.receipt")
                    try:
                        after_obs_receipt_pin_before_receipt_read()
                        committed = _read_receipt(receipt_fd, receipt_name, observation.request_key)
                    finally:
                        os.close(receipt_fd)
                    if committed != observation:
                        raise RuntimeError("observation receipt identity does not match")
                    body_fd = _open_regular(
                        request_fd, f"{observation.observation_id}.bin", "observation.body"
                    )
                    try:
                        after_obs_body_pin_before_body_read()
                        body = _read_fd(body_fd)
                    finally:
                        os.close(body_fd)
                    if sha256(body).hexdigest() != committed.content_hash:
                        raise RuntimeError(
                            f"invalid committed observation: {committed.observation_id}"
                        )
                    _final_drift_check(
                        self._root, root_fd, raw_fd, request_fd, observation.request_key
                    )
                    before_obs_return()
                    _final_drift_check(
                        self._root, root_fd, raw_fd, request_fd, observation.request_key
                    )
                    return body
                finally:
                    os.close(request_fd)
            finally:
                os.close(raw_fd)

    @contextmanager
    def _locked_root(self) -> Iterator[int]:
        _require_posix_storage()
        with _pinned_root(self._root) as pinned_root:
            root_fd = pinned_root.fd
            after_obs_root_pin_before_lock_open()
            lock_fd = _open_lock(root_fd)
            try:
                after_obs_lock_pin_before_flock()
                _assert_child_identity(root_fd, ".lock", lock_fd, "observation.lock")
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            except BaseException:
                os.close(lock_fd)
                raise
            try:
                after_obs_lock_flock_before_yield()
                _assert_child_identity(root_fd, ".lock", lock_fd, "observation.lock")
                yield root_fd
            except BaseException as error:
                try:
                    _final_lock_drift_check(pinned_root, root_fd, lock_fd)
                except StorageContainmentError as drift:
                    error.add_note(f"final lock drift: {drift}")
                cleanup_error: OSError | None = None
                try:
                    _unlock_and_close(lock_fd)
                except OSError as failure:
                    cleanup_error = failure
                if cleanup_error is not None:
                    error.add_note(f"lock cleanup failed: {cleanup_error}")
                    raise error from cleanup_error
                raise
            else:
                try:
                    _final_lock_drift_check(pinned_root, root_fd, lock_fd)
                except StorageContainmentError as error:
                    try:
                        _unlock_and_close(lock_fd)
                    except OSError as unlock_failure:
                        error.add_note(f"lock cleanup failed: {unlock_failure}")
                        raise error from unlock_failure
                    raise
                _unlock_and_close(lock_fd)

    def _committed_observations(self, root_fd: int) -> list[Observation]:
        try:
            raw_fd = _open_dir(root_fd, "raw", "observation.raw", create=False)
            after_obs_raw_pin_before_request_open()
        except FileNotFoundError:
            return []
        try:
            before_obs_raw_enumeration()
            records: list[Observation] = []
            for request_name in sorted(os.listdir(raw_fd)):
                if not _is_digest(request_name):
                    raise _containment("STORAGE_ENTRY_TYPE_INVALID", "observation.request")
                request_fd = _open_dir(raw_fd, request_name, "observation.request", create=False)
                try:
                    for name in sorted(os.listdir(request_fd)):
                        if name.endswith(".bin"):
                            _require_regular_entry(request_fd, name, "observation.body")
                            continue
                        if not name.endswith(".json"):
                            raise _containment("STORAGE_ENTRY_TYPE_INVALID", "observation.receipt")
                        receipt_fd = _open_regular(request_fd, name, "observation.receipt")
                        try:
                            after_obs_receipt_pin_before_receipt_read()
                            observation = _read_receipt(receipt_fd, name, request_name)
                        finally:
                            os.close(receipt_fd)
                        if name != f"{observation.observation_id}.json":
                            raise _containment("STORAGE_ENTRY_CHANGED", "observation.receipt")
                        body_fd = _open_regular(
                            request_fd, f"{observation.observation_id}.bin", "observation.body"
                        )
                        try:
                            after_obs_body_pin_before_body_read()
                            body = _read_fd(body_fd)
                        finally:
                            os.close(body_fd)
                        if sha256(body).hexdigest() != observation.content_hash:
                            raise RuntimeError(
                                f"invalid committed observation: {observation.observation_id}"
                            )
                        records.append(observation)
                finally:
                    os.close(request_fd)
            _assert_child_identity(root_fd, "raw", raw_fd, "observation.raw")
            return sorted(records, key=lambda item: item.observation_id)
        finally:
            os.close(raw_fd)

    def _append_index(self, root_fd: int, observation: Observation) -> None:
        try:
            fd = os.open(
                "index.jsonl",
                os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=root_fd,
            )
        except OSError as error:
            raise _containment("STORAGE_ENTRY_TYPE_INVALID", "observation.index") from error
        try:
            _require_regular_fd(fd, "observation.index")
            _write_all(fd, canonical_json(observation) + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)


def _supports_replace_dir_fds() -> bool:
    replace = getattr(os, "replace", None)
    if not callable(replace):
        return False
    try:
        return {"src_dir_fd", "dst_dir_fd"} <= inspect.signature(replace).parameters.keys()
    except (TypeError, ValueError):
        return False


def _require_posix_storage() -> None:
    required_functions = (
        "close",
        "dup",
        "fdopen",
        "fstat",
        "fsync",
        "getpid",
        "link",
        "listdir",
        "mkdir",
        "open",
        "replace",
        "stat",
        "unlink",
        "write",
    )
    required_flags = (
        "O_APPEND",
        "O_CREAT",
        "O_DIRECTORY",
        "O_EXCL",
        "O_NOFOLLOW",
        "O_RDONLY",
        "O_RDWR",
        "O_WRONLY",
    )
    dir_fd_names = ("open", "stat", "mkdir", "link", "unlink")
    follow_symlink_names = ("stat", "link")
    if (
        fcntl is None
        or not callable(getattr(fcntl, "flock", None))
        or not all(hasattr(fcntl, flag) for flag in ("LOCK_EX", "LOCK_UN"))
        or not all(callable(getattr(os, name, None)) for name in required_functions)
        or not all(hasattr(os, flag) for flag in required_flags)
        or not all(getattr(os, name) in getattr(os, "supports_dir_fd", ()) for name in dir_fd_names)
        or not all(
            getattr(os, name) in getattr(os, "supports_follow_symlinks", ())
            for name in follow_symlink_names
        )
        or os.listdir not in getattr(os, "supports_fd", ())
        or not _supports_replace_dir_fds()
    ):
        raise StorageCapabilityError("posix_descriptor_relative_storage")


def _containment(code: str, component: str) -> StorageContainmentError:
    return StorageContainmentError(code, component)


def _same(first: os.stat_result, second: os.stat_result) -> bool:
    return (
        first.st_dev == second.st_dev
        and first.st_ino == second.st_ino
        and stat.S_IFMT(first.st_mode) == stat.S_IFMT(second.st_mode)
    )


class _PinnedRoot:
    def __init__(self, fd: int, bindings: list[tuple[int, str, int]]) -> None:
        self.fd = fd
        self._bindings = bindings

    def final_ancestor_drift_errors(self) -> list[StorageContainmentError]:
        errors: list[StorageContainmentError] = []
        for parent_fd, name, child_fd in self._bindings:
            try:
                _assert_child_identity(parent_fd, name, child_fd, "observation.root")
            except StorageContainmentError as error:
                drift = _containment("STORAGE_FINAL_DRIFT", "observation.root")
                drift.__cause__ = error
                errors.append(drift)
        return errors

    def assert_ancestors(self) -> None:
        errors = self.final_ancestor_drift_errors()
        if errors:
            raise errors[0]


@contextmanager
def _pinned_root(path: Path) -> Iterator[_PinnedRoot]:
    """Open configured root components without ever traversing a pathname unchecked."""
    base = "/" if path.is_absolute() else "."
    try:
        base_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        raise _containment("STORAGE_ENTRY_TYPE_INVALID", "observation.root") from error
    try:
        _require_directory_fd(base_fd, "observation.root")
    except BaseException:
        os.close(base_fd)
        raise
    fds = [base_fd]
    bindings: list[tuple[int, str, int]] = []
    pinned_root: _PinnedRoot | None = None
    primary_error: BaseException | None = None
    try:
        for part in path.parts:
            if part in ("", ".", path.anchor):
                continue
            parent_fd = fds[-1]
            child_fd = _open_dir(parent_fd, part, "observation.root", create=True, mode=0o777)
            bindings.append((parent_fd, part, child_fd))
            fds.append(child_fd)
        pinned_root = _PinnedRoot(fds[-1], bindings)
        try:
            yield pinned_root
        except BaseException as error:
            for drift in pinned_root.final_ancestor_drift_errors():
                error.add_note(f"final root drift: {drift}")
            raise
        else:
            drift_errors = pinned_root.final_ancestor_drift_errors()
            if drift_errors:
                raise drift_errors[0]
    except BaseException as error:
        primary_error = error
        raise
    finally:
        close_errors: list[OSError] = []
        for fd in reversed(fds):
            try:
                os.close(fd)
            except OSError as close_error:
                close_errors.append(close_error)
        if close_errors:
            if primary_error is not None:
                for cleanup_failure in close_errors:
                    primary_error.add_note(f"root descriptor cleanup failed: {cleanup_failure}")
            elif len(close_errors) == 1:
                raise close_errors[0]
            else:
                raise ExceptionGroup("root descriptor cleanup failed", close_errors)


def _open_lock(root_fd: int) -> int:
    try:
        os.stat(".lock", dir_fd=root_fd, follow_symlinks=False)
    except FileNotFoundError:
        try:
            fd = os.open(
                ".lock",
                os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=root_fd,
            )
        except FileExistsError:
            raise _containment("STORAGE_CREATE_COLLISION", "observation.lock") from None
        except OSError as error:
            raise _containment("STORAGE_ENTRY_TYPE_INVALID", "observation.lock") from error
    except OSError as error:
        raise _containment("STORAGE_ENTRY_TYPE_INVALID", "observation.lock") from error
    else:
        try:
            fd = os.open(".lock", os.O_RDWR | os.O_NOFOLLOW, dir_fd=root_fd)
        except OSError as error:
            raise _containment("STORAGE_ENTRY_CHANGED", "observation.lock") from error
    try:
        _require_regular_fd(fd, "observation.lock")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _unlock_and_close(lock_fd: int) -> None:
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)


def _open_dir(parent_fd: int, name: str, component: str, *, create: bool, mode: int = 0o700) -> int:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not create:
            raise
        try:
            os.mkdir(name, mode, dir_fd=parent_fd)
        except FileExistsError:
            raise _containment("STORAGE_CREATE_COLLISION", component) from None
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if not stat.S_ISDIR(before.st_mode):
        raise _containment("STORAGE_ENTRY_TYPE_INVALID", component)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as error:
        raise _containment("STORAGE_ENTRY_CHANGED", component) from error
    try:
        after = os.fstat(fd)
        if not _same(before, after):
            raise _containment("STORAGE_ENTRY_CHANGED", component)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_regular(parent_fd: int, name: str, component: str) -> int:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        raise _containment("STORAGE_ENTRY_CHANGED", component) from error
    if not stat.S_ISREG(before.st_mode):
        raise _containment("STORAGE_ENTRY_TYPE_INVALID", component)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as error:
        raise _containment("STORAGE_ENTRY_CHANGED", component) from error
    try:
        after = os.fstat(fd)
        if not _same(before, after):
            raise _containment("STORAGE_ENTRY_CHANGED", component)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _write_exclusive(parent_fd: int, name: str, content: bytes, component: str) -> None:
    temporary = f".{name}.{secrets.token_hex(8)}.tmp"
    fd = -1
    try:
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent_fd
        )
        _require_regular_fd(fd, component)
        _write_all(fd, content)
        os.fsync(fd)
        if component == "observation.body":
            before_obs_body_temp_publish()
        else:
            before_obs_receipt_temp_publish()
        _assert_child_identity(parent_fd, temporary, fd, component)
        try:
            os.link(
                temporary, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False
            )
        except FileExistsError:
            raise _containment("STORAGE_CREATE_COLLISION", component) from None
        except OSError as error:
            raise _containment("STORAGE_ENTRY_CHANGED", component) from error
        _assert_child_identity(parent_fd, name, fd, component)
        _fsync_directory(parent_fd)
    finally:
        if fd >= 0:
            try:
                os.unlink(temporary, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
            os.close(fd)


def _replace_index(root_fd: int, content: bytes) -> None:
    temporary = f".index.jsonl.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = -1
    try:
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=root_fd
        )
        _require_regular_fd(fd, "observation.index")
        _write_all(fd, content)
        os.fsync(fd)
        before_obs_index_temp_publish()
        _assert_child_identity(root_fd, temporary, fd, "observation.index")
        try:
            os.replace(temporary, "index.jsonl", src_dir_fd=root_fd, dst_dir_fd=root_fd)
        except OSError as error:
            raise _containment("STORAGE_ENTRY_CHANGED", "observation.index") from error
        _assert_child_identity(root_fd, "index.jsonl", fd, "observation.index")
        _fsync_directory(root_fd)
    finally:
        if fd >= 0:
            try:
                os.unlink(temporary, dir_fd=root_fd)
            except FileNotFoundError:
                pass
            os.close(fd)


def _write_all(fd: int, content: bytes) -> None:
    view = memoryview(content)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short observation store write")
        view = view[written:]


def _read_fd(fd: int) -> bytes:
    with os.fdopen(os.dup(fd), "rb") as file:
        return file.read()


def _require_directory_fd(fd: int, component: str) -> None:
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        raise _containment("STORAGE_ENTRY_TYPE_INVALID", component)


def _require_regular_fd(fd: int, component: str) -> None:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise _containment("STORAGE_ENTRY_TYPE_INVALID", component)


def _require_regular_entry(parent_fd: int, name: str, component: str) -> None:
    fd = _open_regular(parent_fd, name, component)
    os.close(fd)


def _fsync_directory(fd: int) -> None:
    os.fsync(fd)


def _assert_root_identity(root: Path, root_fd: int) -> None:
    try:
        current = os.stat(root, follow_symlinks=False)
    except OSError as error:
        raise _containment("STORAGE_FINAL_DRIFT", "observation.root") from error
    if not _same(current, os.fstat(root_fd)):
        raise _containment("STORAGE_FINAL_DRIFT", "observation.root")


def _assert_child_identity(parent_fd: int, name: str, fd: int, component: str) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        raise _containment("STORAGE_ENTRY_CHANGED", component) from error
    if not _same(current, os.fstat(fd)):
        raise _containment("STORAGE_ENTRY_CHANGED", component)


def _final_drift_check(
    root: Path, root_fd: int, raw_fd: int, request_fd: int, request_name: str
) -> None:
    before_obs_root_raw_request_drift_check()
    _assert_root_identity(root, root_fd)
    _assert_child_identity(root_fd, "raw", raw_fd, "observation.raw")
    _assert_child_identity(raw_fd, request_name, request_fd, "observation.request")


def _final_lock_drift_check(pinned_root: _PinnedRoot, root_fd: int, lock_fd: int) -> None:
    pinned_root.assert_ancestors()
    _assert_child_identity(root_fd, ".lock", lock_fd, "observation.lock")


def _is_digest(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _observation_id(
    *,
    attempt_id: str,
    request_key: str,
    endpoint: str,
    params: tuple[tuple[str, str], ...],
    fetched_at: datetime,
    status: int,
    headers: tuple[tuple[str, str], ...],
    content_hash: str,
    source_available_at: datetime | None,
) -> str:
    return sha256_hex(
        {
            "attempt_id": attempt_id,
            "content_hash": content_hash,
            "endpoint": endpoint,
            "fetched_at": fetched_at,
            "headers": headers,
            "params": params,
            "request_key": request_key,
            "source_available_at": source_available_at,
            "status": status,
        }
    )


def _read_receipt(fd: int, name: str, request_key: str) -> Observation:
    raw = _read_fd(fd)
    try:
        value: dict[str, Any] = json.loads(raw)
        for field in ("fetched_at", "source_available_at"):
            if value[field] is not None:
                value[field] = datetime.fromisoformat(value[field])
        value["params"] = tuple(tuple(item) for item in value["params"])
        value["headers"] = tuple(tuple(item) for item in value["headers"])
        observation = Observation(**value)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid observation receipt: {name}") from error
    expected_raw = f"raw/{request_key}/{observation.observation_id}.bin"
    if (
        not _is_digest(observation.observation_id)
        or not _is_digest(observation.attempt_id)
        or not _is_digest(observation.request_key)
        or observation.request_key != request_key
        or observation.raw_path != expected_raw
        or name != f"{observation.observation_id}.json"
    ):
        raise RuntimeError(f"receipt path does not match identity: {name}")
    if canonical_json(observation) != raw:
        raise RuntimeError(f"tampered observation receipt: {name}")
    try:
        valid = (
            isinstance(observation.endpoint, str)
            and bool(observation.endpoint)
            and isinstance(observation.status, int)
            and not isinstance(observation.status, bool)
            and _is_digest(observation.content_hash)
            and all(
                len(item) == 2 and all(isinstance(value, str) for value in item)
                for item in observation.params
            )
            and len({key for key, _ in observation.params}) == len(observation.params)
            and all(
                len(item) == 2
                and all(isinstance(value, str) for value in item)
                and item[0] == item[0].lower()
                for item in observation.headers
            )
            and len({key for key, _ in observation.headers}) == len(observation.headers)
            and observation.request_id == observation.request_key
            and observation.request_key
            == sha256_hex({"endpoint": observation.endpoint, "params": dict(observation.params)})
            and observation.params == tuple(sorted(observation.params))
            and observation.headers == tuple(sorted(observation.headers))
            and observation.fetched_at.tzinfo is not None
            and observation.fetched_at.utcoffset() == UTC.utcoffset(observation.fetched_at)
            and (
                observation.source_available_at is None
                or (
                    observation.source_available_at.tzinfo is not None
                    and observation.source_available_at.utcoffset()
                    == UTC.utcoffset(observation.source_available_at)
                )
            )
            and observation.observation_id
            == _observation_id(
                attempt_id=observation.attempt_id,
                request_key=observation.request_key,
                endpoint=observation.endpoint,
                params=observation.params,
                fetched_at=observation.fetched_at,
                status=observation.status,
                headers=observation.headers,
                content_hash=observation.content_hash,
                source_available_at=observation.source_available_at,
            )
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise RuntimeError(f"invalid observation receipt: {name}")
    return observation


class AppendOnlyCollector:
    def __init__(
        self,
        *,
        transport: MlbTransport,
        store: AppendOnlyObservationStore,
        authorizer: HoldoutCollectorAuthorizer,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._transport = transport
        self._store = store
        self._authorizer = authorizer
        self._clock = clock or (lambda: datetime.now(UTC))

    @staticmethod
    def request_key(endpoint: str, params: Mapping[str, str]) -> str:
        return sha256_hex({"endpoint": endpoint, "params": dict(params)})

    def collect(self, *, season: int, endpoint: str, params: Mapping[str, str]) -> Observation:
        self._authorizer.require_read(
            season=season, reader="collector.transport", resource=f"api:{endpoint}"
        )
        response = self._transport.fetch(endpoint=endpoint, params=params)
        fetched_at = self._clock()
        if fetched_at.tzinfo is None:
            raise ValueError("collector clock returned a naive datetime")
        return self._store.append(
            request_key=self.request_key(endpoint, params),
            endpoint=endpoint,
            params=params,
            response=response,
            fetched_at=fetched_at,
        )
