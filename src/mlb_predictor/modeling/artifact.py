"""Canonical, fail-closed artifacts used by model training and runtime inference."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from functools import wraps
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..errors import ArtifactError, StorageCapabilityError


@dataclass(frozen=True)
class DigestSet:
    """Digests for the semantic, canonical, and persisted byte domains."""

    semantic_sha256: str | None
    canonical_sha256: str
    stored_sha256: str
    canonical_size: int
    stored_size: int

    @classmethod
    def for_json(
        cls,
        document: Mapping[str, object],
        *,
        semantic_document: Mapping[str, object] | None = None,
    ) -> DigestSet:
        canonical = canonical_json_bytes(document)
        stored = canonical + b"\n"
        return cls(
            semantic_sha256=(
                sha256_hex(canonical_json_bytes(semantic_document))
                if semantic_document is not None
                else None
            ),
            canonical_sha256=sha256_hex(canonical),
            stored_sha256=sha256_hex(stored),
            canonical_size=len(canonical),
            stored_size=len(stored),
        )


@dataclass(frozen=True)
class PublishedBlob:
    path: Path
    digests: DigestSet
    role: str


class PublicationState(StrEnum):
    ABSENT = "ABSENT"
    TEMP_ONLY = "TEMP_ONLY"
    BLOB_ONLY = "BLOB_ONLY"
    COMMITTED = "COMMITTED"
    CORRUPT = "CORRUPT"


@dataclass(frozen=True)
class PublicationRecovery:
    state: PublicationState
    receipt_path: Path | None
    blob_paths: tuple[Path, ...]
    detail: str


def canonical_json_bytes(value: Any) -> bytes:
    """Encode a finite JSON value deterministically, without a trailing LF."""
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
    """Return the SHA-256 of canonical JSON document bytes (not stored bytes)."""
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
    """Append a new immutable receipt; overwrite is always rejected.

    The returned compatibility digest is the canonical JSON document digest, not
    the digest of the final-LF stored representation.
    """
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


def _read_published_json(base: Path, path: Path) -> dict[str, Any]:
    raw = _read_exact_regular(path, base=base)
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError("unreadable artifact") from error
    if not isinstance(parsed, dict):
        raise ArtifactError("artifact root must be an object")
    _require_finite(parsed)
    if raw != canonical_json_bytes(parsed) + b"\n":
        raise ArtifactError("artifact is not canonical JSON with one final LF")
    return parsed


def artifact_sha256(path: str | Path) -> str:
    """Return a validated artifact's canonical JSON document digest."""
    document = read_json(path)
    return sha256_hex(canonical_json_bytes(document))


def read_bound_json(path: str | Path, expected_sha256: str) -> dict[str, Any]:
    """Read canonical JSON only when its document bytes match the sealed digest."""
    _validate_sha256(expected_sha256, "artifact_sha256")
    document = read_json(path)
    if sha256_hex(canonical_json_bytes(document)) != expected_sha256:
        raise ArtifactError("artifact bytes do not match sealed digest")
    return document


_OPERATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_RECEIPT_SCHEMA = "mlb_predictor.publication.v1"
_BLOB_ROLES = frozenset({"content", "model", "manifest", "receipt"})


_PINNED_PUBLICATION_ROOT: ContextVar[tuple[Path, int, tuple[int, int]] | None] = ContextVar(
    "_PINNED_PUBLICATION_ROOT", default=None
)


def _publication_operation(function: Callable[..., Any]) -> Callable[..., Any]:
    """Pin and preflight the selected filesystem for one publication operation."""

    @wraps(function)
    def wrapped(root: Path, *args: Any, **kwargs: Any) -> Any:
        _require_publication_capabilities()
        base = _publication_root(root)
        descriptor = _open_directory_no_follow(base)
        status = os.fstat(descriptor)
        token = _PINNED_PUBLICATION_ROOT.set((base, descriptor, (status.st_dev, status.st_ino)))
        try:
            _preflight_publication_filesystem(base)
            result = function(root, *args, **kwargs)
            final_status = os.stat(base, follow_symlinks=False)
            if (final_status.st_dev, final_status.st_ino) != (status.st_dev, status.st_ino):
                raise ArtifactError("publication root identity changed")
            return result
        except (ArtifactError, OSError) as error:
            if function.__name__ == "recover_publication":
                return PublicationRecovery(PublicationState.CORRUPT, None, (), str(error))  # type: ignore[return-value]
            raise
        finally:
            _PINNED_PUBLICATION_ROOT.reset(token)
            os.close(descriptor)

    return wrapped


@_publication_operation
def publish_blob(
    root: Path,
    document: Mapping[str, object],
    *,
    operation_id: str,
    role: str,
    semantic_document: Mapping[str, object] | None = None,
) -> PublishedBlob:
    """Durably publish canonical bytes with an immutable semantic role binding."""
    _require_publication_capabilities()
    if role not in _BLOB_ROLES:
        raise ArtifactError("invalid blob role")
    if role == "content":
        if semantic_document is not None:
            raise ArtifactError("content blobs must not declare a semantic digest")
    elif semantic_document is None:
        raise ArtifactError("semantic blob roles require a semantic document")
    _validate_operation_id(operation_id)
    digests = DigestSet.for_json(document, semantic_document=semantic_document)
    payload = canonical_json_bytes(document) + b"\n"
    base = _publication_root(root)
    blob_directory = _safe_directory(base, "blobs", "sha256")
    target = blob_directory / digests.stored_sha256
    _assert_safe_regular_or_missing(target, base=base)
    if _exists_regular(base, target):
        if _read_exact_regular(target, base=base) != payload:
            raise ArtifactError("blob digest collision has different stored bytes")
        _record_operation_blob(base, operation_id, digests, role)
        _verify_published_blob(base, target, digests)
        return PublishedBlob(target, digests, role)
    staging = _staging_path(base, operation_id, f"blob-{digests.stored_sha256}")
    _write_staged(base, staging, payload)
    try:
        _adopt_exact(base, staging, target, payload)
    finally:
        _unlink_if_exists(base, staging)
    _fsync_directory(blob_directory, base=base)
    _record_operation_blob(base, operation_id, digests, role)
    _verify_published_blob(base, target, digests)
    _remove_empty_staging(base, operation_id)
    return PublishedBlob(target, digests, role)


@_publication_operation
def publish_receipt(
    root: Path,
    name: str,
    document: Mapping[str, object],
    *,
    operation_id: str,
    blobs: Mapping[str, PublishedBlob],
) -> Path:
    """Publish a receipt after validating every referenced immutable blob."""
    _require_publication_capabilities()
    _validate_operation_id(operation_id)
    _validate_receipt_name(name)
    canonical_json_bytes(document)
    if not isinstance(blobs, Mapping) or any(not isinstance(key, str) for key in blobs):
        raise ArtifactError("receipt blobs must be a string-keyed mapping")
    base = _publication_root(root)
    descriptors = {key: _blob_descriptor(base, blob, operation_id) for key, blob in blobs.items()}
    receipt_document: dict[str, object] = {
        "blobs": descriptors,
        "document": dict(document),
        "operation_id": operation_id,
        "schema": _RECEIPT_SCHEMA,
    }
    payload = canonical_json_bytes(receipt_document) + b"\n"
    receipt_directory = _safe_directory(base, "receipts")
    target = receipt_directory / name
    _assert_safe_regular_or_missing(target, base=base)
    if _exists_regular(base, target):
        if _read_exact_regular(target, base=base) != payload:
            raise ArtifactError("immutable receipt already exists with different bytes")
        _validate_receipt(base, target, operation_id)
        return target
    staging = _staging_path(base, operation_id, f"receipt-{name}")
    _write_staged(base, staging, payload)
    try:
        _adopt_exact(base, staging, target, payload)
    finally:
        _unlink_if_exists(base, staging)
    _fsync_directory(receipt_directory, base=base)
    _validate_receipt(base, target, operation_id)
    _remove_empty_staging(base, operation_id)
    return target


@_publication_operation
def recover_publication(root: Path, name: str, *, operation_id: str) -> PublicationRecovery:
    """Classify a publication restart without repairing ambiguous state."""
    try:
        _require_publication_capabilities()
        base = _publication_root(root)
        _validate_operation_id(operation_id)
        _validate_receipt_name(name)
        receipt_directory = _optional_directory(base, "receipts")
        receipt = base / "receipts" / name
        if receipt_directory is not None:
            _assert_safe_regular_or_missing(receipt, base=base)
        staging = _optional_directory(base, ".staging", operation_id)
        if receipt_directory is not None and _exists_regular(base, receipt):
            blob_paths = _validate_receipt(base, receipt, operation_id)
            if staging is not None:
                expected_staging_name = f"receipt-{name}"
                receipt_payload = _read_exact_regular(receipt, base=base)
                for staged in _directory_entries(base, staging):
                    if (
                        staged.name != expected_staging_name
                        or _read_exact_regular(staged, base=base) != receipt_payload
                    ):
                        raise ArtifactError("ambiguous staging state alongside receipt")
            return PublicationRecovery(
                PublicationState.COMMITTED,
                receipt,
                blob_paths,
                "receipt and blobs validate",
            )
        if staging is not None:
            return PublicationRecovery(PublicationState.TEMP_ONLY, None, (), "staging files remain")
        blobs = _operation_blob_paths(base, operation_id)
        if blobs:
            return PublicationRecovery(
                PublicationState.BLOB_ONLY, None, blobs, "published blobs have no receipt"
            )
        return PublicationRecovery(PublicationState.ABSENT, None, (), "no publication files found")
    except (ArtifactError, OSError) as error:
        return PublicationRecovery(PublicationState.CORRUPT, None, (), str(error))


@_publication_operation
def read_committed_blob(
    root: Path, receipt_name: str, key: str, *, role: str | None = None
) -> tuple[dict[str, Any], DigestSet]:
    """Read a receipt-bound blob; mutable compatibility paths are never authority."""
    _validate_receipt_name(receipt_name)
    if not isinstance(key, str) or not key:
        raise ArtifactError("receipt blob key is invalid")
    base = _publication_root(root)
    receipt_path = base / "receipts" / receipt_name
    wrapper = _read_published_json(base, receipt_path)
    operation_id = wrapper.get("operation_id")
    blobs = wrapper.get("blobs")
    if not isinstance(operation_id, str) or not isinstance(blobs, Mapping):
        raise ArtifactError("published receipt wrapper is invalid")
    recovery = recover_publication(base, receipt_name, operation_id=operation_id)
    if recovery.state is not PublicationState.COMMITTED:
        raise ArtifactError(f"receipt publication is not committed: {recovery.detail}")
    descriptor = blobs.get(key)
    if not isinstance(descriptor, Mapping):
        raise ArtifactError("committed receipt lacks required blob")
    path = _validate_descriptor(base, descriptor)
    if role is not None and descriptor.get("role") != role:
        raise ArtifactError("committed receipt blob has an invalid role")
    document = _read_published_json(base, path)
    digests = DigestSet.for_json(document)
    if (
        digests.canonical_sha256 != descriptor["canonical_sha256"]
        or digests.stored_sha256 != descriptor["stored_sha256"]
    ):
        raise ArtifactError("committed receipt blob digest mismatch")
    return document, digests


def _require_publication_capabilities() -> None:
    """Reject hosts without the descriptor-relative durability contract before mutation."""
    if os.name != "posix":
        raise StorageCapabilityError("posix")
    required = (
        ("O_NOFOLLOW", getattr(os, "O_NOFOLLOW", None)),
        ("O_DIRECTORY", getattr(os, "O_DIRECTORY", None)),
        ("open", getattr(os, "open", None)),
        ("fsync", getattr(os, "fsync", None)),
        ("link", getattr(os, "link", None)),
    )
    for capability, value in required:
        if value is None or (capability in {"open", "fsync", "link"} and not callable(value)):
            raise StorageCapabilityError(f"os.{capability}")


def _preflight_publication_filesystem(base: Path) -> None:
    """Exercise durability primitives on the selected filesystem before publication."""

    descriptor, probe_name = _parent_descriptor(base, base / ".publication-probe")
    linked_name = f"{probe_name}.link"
    try:
        for name in (linked_name, probe_name):
            try:
                os.unlink(name, dir_fd=descriptor)
            except FileNotFoundError:
                pass
        os.fsync(descriptor)
        file_descriptor = os.open(
            probe_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=descriptor,
        )
        try:
            os.write(file_descriptor, b"probe")
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)
        os.link(
            probe_name,
            linked_name,
            src_dir_fd=descriptor,
            dst_dir_fd=descriptor,
            follow_symlinks=False,
        )
        try:
            os.link(
                probe_name,
                linked_name,
                src_dir_fd=descriptor,
                dst_dir_fd=descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            pass
        else:
            raise StorageCapabilityError("selected filesystem no-replace")
        os.fsync(descriptor)
        os.unlink(linked_name, dir_fd=descriptor)
        os.unlink(probe_name, dir_fd=descriptor)
        os.fsync(descriptor)
    except StorageCapabilityError:
        raise
    except OSError as error:
        raise StorageCapabilityError("selected filesystem publication durability") from error
    finally:
        for name in (linked_name, probe_name):
            try:
                os.unlink(name, dir_fd=descriptor)
            except FileNotFoundError:
                pass
            except OSError:
                pass
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        os.close(descriptor)


def _verify_published_blob(base: Path, path: Path, expected: DigestSet) -> None:
    """Reopen the newly visible blob and verify every durable binding."""
    payload = _read_exact_regular(path, base=base)
    document = _read_published_json(base, path)
    actual = DigestSet.for_json(document)
    if (
        payload != canonical_json_bytes(document) + b"\n"
        or actual.canonical_sha256 != expected.canonical_sha256
        or actual.stored_sha256 != expected.stored_sha256
        or actual.canonical_size != expected.canonical_size
        or actual.stored_size != expected.stored_size
    ):
        raise ArtifactError("published blob verification failed")


def _publication_root(root: Path) -> Path:
    base = Path(root).absolute()
    pinned = _PINNED_PUBLICATION_ROOT.get()
    if pinned is not None:
        pinned_base, _, identity = pinned
        if base != pinned_base:
            raise ArtifactError("publication root changed during operation")
        status = os.stat(base, follow_symlinks=False)
        if (status.st_dev, status.st_ino) != identity or not stat.S_ISDIR(status.st_mode):
            raise ArtifactError("publication root changed during operation")
        return base
    anchor = Path(base.anchor)
    descriptor = _open_directory_no_follow(anchor)
    current = anchor
    try:
        for component in base.parts[1:]:
            created = False
            try:
                os.mkdir(component, dir_fd=descriptor)
                created = True
            except FileExistsError:
                pass
            except OSError as error:
                raise ArtifactError(
                    f"unable to create publication root: {current / component}"
                ) from error
            if created:
                try:
                    os.fsync(descriptor)
                except OSError as error:
                    raise ArtifactError(
                        f"unable to fsync publication root parent: {current}"
                    ) from error
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=descriptor,
                )
            except OSError as error:
                raise ArtifactError(
                    f"unsafe publication root ancestor: {current / component}"
                ) from error
            os.close(descriptor)
            descriptor = next_descriptor
            current = current / component
    finally:
        os.close(descriptor)
    _assert_safe_directory(base)
    return base


def _validate_operation_id(operation_id: str) -> None:
    if not isinstance(operation_id, str) or not _OPERATION_ID.fullmatch(operation_id):
        raise ArtifactError("invalid operation_id")


def _validate_receipt_name(name: str) -> None:
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".json"):
        raise ArtifactError("receipt name must be a basename ending .json")


def _pinned_root_descriptor(base: Path) -> int:
    pinned = _PINNED_PUBLICATION_ROOT.get()
    if pinned is None or pinned[0] != base:
        raise ArtifactError(f"unpinned publication root: {base}")
    status = os.fstat(pinned[1])
    if (status.st_dev, status.st_ino) != pinned[2]:
        raise ArtifactError("publication root identity changed")
    return os.dup(pinned[1])


def _safe_directory(base: Path, *components: str) -> Path:
    """Create and open each publication directory under the pinned root."""
    descriptor = _pinned_root_descriptor(base)
    current = base
    try:
        for component in components:
            created = False
            try:
                os.mkdir(component, dir_fd=descriptor)
                created = True
            except FileExistsError:
                pass
            except OSError as error:
                raise ArtifactError(
                    f"unable to create publication directory: {current / component}"
                ) from error
            if created:
                try:
                    os.fsync(descriptor)
                except OSError as error:
                    raise ArtifactError(
                        f"unable to fsync publication directory: {current}"
                    ) from error
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=descriptor,
                )
            except OSError as error:
                raise ArtifactError(
                    f"unsafe publication directory: {current / component}"
                ) from error
            os.close(descriptor)
            descriptor = next_descriptor
            current = current / component
        return current
    finally:
        os.close(descriptor)


def _optional_directory(base: Path, *components: str) -> Path | None:
    """Open an existing directory chain without following any component."""
    descriptor = _pinned_root_descriptor(base)
    current = base
    try:
        for component in components:
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=descriptor,
                )
            except FileNotFoundError:
                return None
            except OSError as error:
                raise ArtifactError(
                    f"unsafe publication directory: {current / component}"
                ) from error
            os.close(descriptor)
            descriptor = next_descriptor
            current = current / component
        return current
    finally:
        os.close(descriptor)


def _open_directory_no_follow(path: Path) -> int:
    try:
        return os.open(
            path,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as error:
        raise ArtifactError(f"unsafe publication directory: {path}") from error


def _assert_safe_directory(path: Path, *, base: Path | None = None) -> None:
    if base is not None:
        _assert_safe_components(base, path)
    try:
        status = path.lstat()
    except OSError as error:
        raise ArtifactError(f"unreadable publication directory: {path}") from error
    if path.is_symlink() or not stat.S_ISDIR(status.st_mode):
        raise ArtifactError(f"unsafe publication directory: {path}")


def _parent_descriptor(base: Path, path: Path) -> tuple[int, str]:
    try:
        relative = path.relative_to(base)
    except ValueError as error:
        raise ArtifactError(f"unsafe publication path: {path}") from error
    if not relative.parts:
        raise ArtifactError(f"unsafe publication path: {path}")
    pinned = _PINNED_PUBLICATION_ROOT.get()
    if pinned is not None and base == pinned[0]:
        descriptor = os.dup(pinned[1])
    else:
        descriptor = _open_directory_no_follow(base)
    try:
        for component in relative.parts[:-1]:
            next_descriptor = os.open(
                component,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = next_descriptor
    except OSError as error:
        os.close(descriptor)
        raise ArtifactError(f"unsafe publication directory: {base / relative}") from error
    return descriptor, relative.name


def _assert_safe_components(base: Path, path: Path) -> None:
    descriptor, _ = _parent_descriptor(base, path)
    os.close(descriptor)


def _assert_safe_regular_or_missing(path: Path, *, base: Path | None = None) -> None:
    if base is not None:
        _assert_safe_components(base, path)
    try:
        status = path.lstat()
    except FileNotFoundError:
        return
    except OSError as error:
        raise ArtifactError(f"unreadable publication path: {path}") from error
    if path.is_symlink() or not stat.S_ISREG(status.st_mode):
        raise ArtifactError(f"unsafe publication path: {path}")


def _directory_entries(base: Path, path: Path) -> tuple[Path, ...]:
    if path == base:
        descriptor = _pinned_root_descriptor(base)
    else:
        parent_descriptor, name = _parent_descriptor(base, path)
        try:
            descriptor = os.open(
                name,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=parent_descriptor,
            )
        finally:
            os.close(parent_descriptor)
    try:
        return tuple(path / name for name in os.listdir(descriptor))
    except OSError as error:
        raise ArtifactError(f"unreadable publication directory: {path}") from error
    finally:
        os.close(descriptor)


def _exists_regular(base: Path, path: Path) -> bool:
    descriptor, name = _parent_descriptor(base, path)
    try:
        try:
            status = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(status.st_mode):
            raise ArtifactError(f"unsafe publication path: {path}")
        return True
    finally:
        os.close(descriptor)


def _unlink_if_exists(base: Path, path: Path) -> None:
    descriptor, name = _parent_descriptor(base, path)
    try:
        try:
            os.unlink(name, dir_fd=descriptor)
        except FileNotFoundError:
            pass
    finally:
        os.close(descriptor)


def _read_exact_regular(path: Path, *, base: Path | None = None) -> bytes:
    _assert_safe_regular_or_missing(path, base=base)
    if base is None:
        try:
            return path.read_bytes()
        except OSError as error:
            raise ArtifactError(f"unreadable publication file: {path}") from error
    descriptor, name = _parent_descriptor(base, path)
    try:
        file_descriptor = os.open(
            name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=descriptor
        )
        try:
            if not stat.S_ISREG(os.fstat(file_descriptor).st_mode):
                raise ArtifactError(f"unsafe publication path: {path}")
            with os.fdopen(file_descriptor, "rb") as stream:
                return stream.read()
        except OSError as error:
            raise ArtifactError(f"unreadable publication file: {path}") from error
    finally:
        os.close(descriptor)


def _staging_path(base: Path, operation_id: str, leaf: str) -> Path:
    directory = _safe_directory(base, ".staging", operation_id)
    return directory / leaf


def _write_staged(base: Path, path: Path, payload: bytes) -> None:
    _assert_safe_regular_or_missing(path, base=base)
    descriptor, name = _parent_descriptor(base, path)
    try:
        try:
            file_descriptor = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o666,
                dir_fd=descriptor,
            )
        except FileExistsError:
            if _read_exact_regular(path, base=base) != payload:
                raise ArtifactError(f"ambiguous existing staging file: {path}")
            return
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        raise ArtifactError(f"unable to stage artifact: {path}") from error
    finally:
        os.close(descriptor)
    _fsync_directory(path.parent, base=base)


def _adopt_exact(base: Path, staging: Path, target: Path, payload: bytes) -> None:
    _assert_safe_regular_or_missing(staging, base=base)
    _assert_safe_regular_or_missing(target, base=base)
    if target.exists():
        if _read_exact_regular(target, base=base) != payload:
            raise ArtifactError("immutable artifact already exists with different bytes")
        return
    source_descriptor, source_name = _parent_descriptor(base, staging)
    target_descriptor, target_name = _parent_descriptor(base, target)
    try:
        try:
            os.link(
                source_name,
                target_name,
                src_dir_fd=source_descriptor,
                dst_dir_fd=target_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            if _read_exact_regular(target, base=base) != payload:
                raise ArtifactError("immutable artifact already exists with different bytes")
        except OSError as error:
            raise ArtifactError("unable to atomically adopt staged artifact") from error
    finally:
        os.close(source_descriptor)
        os.close(target_descriptor)


def _fsync_directory(path: Path, *, base: Path | None = None) -> None:
    try:
        if base is None:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        elif path == base:
            pinned = _PINNED_PUBLICATION_ROOT.get()
            if pinned is None or pinned[0] != base:
                raise ArtifactError(f"unpinned publication root: {base}")
            descriptor = os.dup(pinned[1])
        else:
            parent_descriptor, name = _parent_descriptor(base, path)
            try:
                descriptor = os.open(
                    name,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=parent_descriptor,
                )
            finally:
                os.close(parent_descriptor)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise ArtifactError(f"unable to fsync directory: {path}") from error


def _blob_descriptor(base: Path, blob: PublishedBlob, operation_id: str) -> dict[str, object]:
    if not isinstance(blob, PublishedBlob):
        raise ArtifactError("receipt blobs must be PublishedBlob values")
    role = blob.role
    if role not in _BLOB_ROLES:
        raise ArtifactError("invalid blob role")
    semantic_sha256 = blob.digests.semantic_sha256
    if role == "content":
        if semantic_sha256 is not None:
            raise ArtifactError("content blob semantic binding mismatch")
    else:
        if not isinstance(semantic_sha256, str):
            raise ArtifactError("semantic blob role requires a semantic digest")
        _validate_sha256(semantic_sha256, "semantic_sha256")
    expected = base / "blobs" / "sha256" / blob.digests.stored_sha256
    if blob.path != expected:
        raise ArtifactError("blob path is not the canonical content-addressed path")
    payload = _read_exact_regular(expected, base=base)
    document = _read_published_json(base, expected)
    if payload != canonical_json_bytes(document) + b"\n":
        raise ArtifactError("blob stored bytes are not canonical")
    actual = DigestSet.for_json(document)
    if (
        actual.canonical_sha256 != blob.digests.canonical_sha256
        or actual.stored_sha256 != blob.digests.stored_sha256
        or actual.canonical_size != blob.digests.canonical_size
        or actual.stored_size != blob.digests.stored_size
    ):
        raise ArtifactError("blob descriptor digest mismatch")
    marker_path = base / ".publications" / operation_id / "blobs" / blob.digests.stored_sha256
    marker = _read_published_json(base, marker_path)
    expected_marker = {
        "canonical_sha256": blob.digests.canonical_sha256,
        "canonical_size": blob.digests.canonical_size,
        "role": role,
        "semantic_sha256": semantic_sha256,
        "stored_sha256": blob.digests.stored_sha256,
        "stored_size": blob.digests.stored_size,
    }
    if marker != expected_marker:
        raise ArtifactError("operation blob semantic binding mismatch")
    return {
        "canonical_sha256": blob.digests.canonical_sha256,
        "canonical_size": blob.digests.canonical_size,
        "path": expected.relative_to(base).as_posix(),
        "role": role,
        "semantic_sha256": semantic_sha256,
        "stored_sha256": blob.digests.stored_sha256,
        "stored_size": blob.digests.stored_size,
    }


def _validate_receipt(base: Path, path: Path, operation_id: str) -> tuple[Path, ...]:
    _assert_safe_regular_or_missing(path, base=base)
    receipt = _read_published_json(base, path)
    if set(receipt) != {"blobs", "document", "operation_id", "schema"}:
        raise ArtifactError("receipt publication schema mismatch")
    if receipt["schema"] != _RECEIPT_SCHEMA or receipt["operation_id"] != operation_id:
        raise ArtifactError("receipt publication identity mismatch")
    if not isinstance(receipt["document"], Mapping) or not isinstance(receipt["blobs"], Mapping):
        raise ArtifactError("receipt publication schema mismatch")
    paths: list[Path] = []
    for key, descriptor in receipt["blobs"].items():
        if not isinstance(key, str) or not isinstance(descriptor, Mapping):
            raise ArtifactError("receipt blob descriptor mismatch")
        paths.append(_validate_descriptor(base, descriptor))
    return tuple(paths)


def _validate_descriptor(base: Path, descriptor: Mapping[str, object]) -> Path:
    required = {
        "canonical_sha256",
        "canonical_size",
        "path",
        "role",
        "semantic_sha256",
        "stored_sha256",
        "stored_size",
    }
    if set(descriptor) != required:
        raise ArtifactError("receipt blob descriptor schema mismatch")
    path_text = descriptor["path"]
    stored_sha = descriptor["stored_sha256"]
    canonical_sha = descriptor["canonical_sha256"]
    semantic_sha = descriptor["semantic_sha256"]
    canonical_size = descriptor["canonical_size"]
    stored_size = descriptor["stored_size"]
    role = descriptor["role"]
    if not isinstance(path_text, str) or Path(path_text).as_posix() != path_text:
        raise ArtifactError("unsafe receipt blob path")
    if not isinstance(stored_sha, str) or not isinstance(canonical_sha, str):
        raise ArtifactError("receipt blob descriptor digest mismatch")
    _validate_sha256(stored_sha, "stored_sha256")
    _validate_sha256(canonical_sha, "canonical_sha256")
    if not isinstance(role, str) or role not in _BLOB_ROLES:
        raise ArtifactError("receipt blob descriptor role mismatch")
    if semantic_sha is not None:
        if not isinstance(semantic_sha, str):
            raise ArtifactError("receipt blob descriptor digest mismatch")
        _validate_sha256(semantic_sha, "semantic_sha256")
    if (role == "content") != (semantic_sha is None):
        raise ArtifactError("receipt blob semantic binding mismatch")
    if (
        not isinstance(canonical_size, int)
        or isinstance(canonical_size, bool)
        or canonical_size < 0
    ):
        raise ArtifactError("receipt blob descriptor size mismatch")
    if (
        not isinstance(stored_size, int)
        or isinstance(stored_size, bool)
        or stored_size != canonical_size + 1
    ):
        raise ArtifactError("receipt blob descriptor size mismatch")
    expected_text = f"blobs/sha256/{stored_sha}"
    if path_text != expected_text:
        raise ArtifactError("receipt blob path is not canonical")
    path = base / path_text
    payload = _read_exact_regular(path, base=base)
    if (
        len(payload) != stored_size
        or sha256_hex(payload) != stored_sha
        or not payload.endswith(b"\n")
    ):
        raise ArtifactError("receipt blob stored bytes mismatch")
    document = _read_published_json(base, path)
    digests = DigestSet.for_json(document)
    if digests.canonical_sha256 != canonical_sha or digests.canonical_size != canonical_size:
        raise ArtifactError("receipt blob canonical bytes mismatch")
    # The semantic view is not stored in the receipt, but its required role,
    # digest syntax, and durable canonical/stored binding are validated.
    return path


def _record_operation_blob(base: Path, operation_id: str, digests: DigestSet, role: str) -> None:
    directory = _safe_directory(base, ".publications", operation_id, "blobs")
    target = directory / digests.stored_sha256
    marker = {
        "canonical_sha256": digests.canonical_sha256,
        "canonical_size": digests.canonical_size,
        "role": role,
        "semantic_sha256": digests.semantic_sha256,
        "stored_sha256": digests.stored_sha256,
        "stored_size": digests.stored_size,
    }
    payload = canonical_json_bytes(marker) + b"\n"
    _assert_safe_regular_or_missing(target, base=base)
    if _exists_regular(base, target):
        if _read_exact_regular(target, base=base) != payload:
            raise ArtifactError("operation blob marker mismatch")
        return
    staging = _staging_path(base, operation_id, f"marker-{digests.stored_sha256}")
    _write_staged(base, staging, payload)
    try:
        _adopt_exact(base, staging, target, payload)
    finally:
        _unlink_if_exists(base, staging)
    _fsync_directory(directory, base=base)
    _remove_empty_staging(base, operation_id)


def _remove_empty_staging(base: Path, operation_id: str) -> None:
    staging_root = base / ".staging"
    if _optional_directory(base, ".staging") is None:
        return
    directory = staging_root / operation_id
    if _optional_directory(base, ".staging", operation_id) is None:
        return
    try:
        _rmdir_if_empty(base, directory)
        _fsync_directory(staging_root, base=base)
    except FileNotFoundError:
        return
    except OSError:
        # Non-empty staging is evidence for recovery, not a condition to repair.
        return
    try:
        _rmdir_if_empty(base, staging_root)
        _fsync_directory(base, base=base)
    except FileNotFoundError:
        return
    except OSError:
        return


def _rmdir_if_empty(base: Path, path: Path) -> None:
    descriptor, name = _parent_descriptor(base, path)
    try:
        os.rmdir(name, dir_fd=descriptor)
    finally:
        os.close(descriptor)


def _operation_blob_paths(base: Path, operation_id: str) -> tuple[Path, ...]:
    directory = _optional_directory(base, ".publications", operation_id, "blobs")
    if directory is None:
        return ()
    paths: list[Path] = []
    for marker in _directory_entries(base, directory):
        _assert_safe_regular_or_missing(marker, base=base)
        marker_document = _read_published_json(base, marker)
        required = {
            "canonical_sha256",
            "canonical_size",
            "role",
            "semantic_sha256",
            "stored_sha256",
            "stored_size",
        }
        if set(marker_document) != required or marker.name != marker_document["stored_sha256"]:
            raise ArtifactError("operation blob marker mismatch")
        paths.append(
            _validate_descriptor(
                base,
                {
                    "canonical_sha256": marker_document["canonical_sha256"],
                    "canonical_size": marker_document["canonical_size"],
                    "role": marker_document["role"],
                    "path": f"blobs/sha256/{marker_document['stored_sha256']}",
                    "semantic_sha256": marker_document["semantic_sha256"],
                    "stored_sha256": marker_document["stored_sha256"],
                    "stored_size": marker_document["stored_size"],
                },
            )
        )
    return tuple(paths)


@dataclass(frozen=True)
class Receipt:
    state: str
    predecessor_sha256: str | None
    payload: Mapping[str, Any]
    sha256: str

    @classmethod
    def create(
        cls, *, state: str, predecessor_sha256: str | None, payload: Mapping[str, Any]
    ) -> Receipt:
        if not isinstance(state, str) or not state:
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
        if not isinstance(state, str) or not state or not isinstance(digest, str):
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
