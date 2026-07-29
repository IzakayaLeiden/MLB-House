"""Point-in-time dataset snapshots and descriptor-confined artifact storage."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised on non-POSIX platforms.
    fcntl = None  # type: ignore[assignment]
import inspect
import os
import secrets
import stat
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Protocol

from ..errors import StorageCapabilityError, StorageContainmentError
from .version import canonical_json, dataset_version, sha256_hex


def _is_digest(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _is_contained_uri(uri: str) -> bool:
    """Accept only relative, platform-neutral artifact references."""
    posix = PurePosixPath(uri)
    windows = PureWindowsPath(uri)
    return (
        not posix.is_absolute()
        and not windows.is_absolute()
        and not windows.drive
        and not windows.root
        and ":" not in uri
        and ".." not in posix.parts
        and ".." not in windows.parts
    )


def _manifest_version(
    *,
    season: int,
    schema_hash: str,
    population_hash: str,
    feature_hash: str,
    label_hash: str | None,
    observation_ids: Sequence[str],
    game_type_hash: str,
) -> str:
    """Bind identity to season and the sealed game-type contract, not artifact location."""
    return sha256_hex(
        {
            "content_version": dataset_version(
                schema_hash=schema_hash,
                population_hash=population_hash,
                feature_hash=feature_hash,
                label_hash=label_hash,
                observation_ids=observation_ids,
                game_type_hash=game_type_hash,
            ),
            "game_type_hash": game_type_hash,
            "season": season,
        }
    )


class HoldoutReadAuthorizer(Protocol):
    def require_read(self, *, season: int, reader: str, resource: str) -> None: ...


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Dataset identity binds content, season, and game types; URIs are location-independent."""

    season: int
    schema_hash: str
    population_hash: str
    feature_hash: str
    label_hash: str | None
    observation_ids: tuple[str, ...]
    game_type_hash: str
    version: str
    feature_uri: str = ""
    label_uri: str | None = None

    def __post_init__(self) -> None:
        _validate_season(self.season)
        if not self.observation_ids or len(set(self.observation_ids)) != len(self.observation_ids):
            raise ValueError("dataset manifest requires unique observation provenance")
        if any(not observation_id for observation_id in self.observation_ids):
            raise ValueError("dataset manifest observation provenance cannot be empty")
        if not self.feature_uri or self.label_hash is not None and not self.label_uri:
            raise ValueError("dataset manifest requires committed artifact URIs")
        for uri in (self.feature_uri, self.label_uri):
            if uri is not None and not _is_contained_uri(uri):
                raise ValueError("dataset artifact URI must be contained")
        for digest in (
            self.schema_hash,
            self.population_hash,
            self.feature_hash,
            self.label_hash,
            self.game_type_hash,
        ):
            if digest is not None and not _is_digest(digest):
                raise ValueError("dataset manifest hashes must be lowercase SHA-256 digests")
        if self.version != _manifest_version(
            season=self.season,
            schema_hash=self.schema_hash,
            population_hash=self.population_hash,
            feature_hash=self.feature_hash,
            label_hash=self.label_hash,
            observation_ids=self.observation_ids,
            game_type_hash=self.game_type_hash,
        ):
            raise ValueError("dataset manifest version is not bound to its provenance")


def _validate_season(season: int) -> None:
    if not isinstance(season, int) or isinstance(season, bool) or not 2014 <= season <= 2025:
        raise ValueError("dataset season must be within 2014 through 2025")


def _validate_name(name: str) -> None:
    if (
        not name
        or Path(name).name != name
        or PureWindowsPath(name).name != name
        or not _is_contained_uri(name)
        or name in {".", ".."}
    ):
        raise ValueError("dataset name must be a single filename")


class DatasetStore:
    """Stores feature and label bytes through pinned POSIX directory descriptors."""

    _KINDS = frozenset({"features", "labels", "manifests"})

    def __init__(self, root: Path, authorizer: HoldoutReadAuthorizer) -> None:
        # Deliberately retain descriptors only: construction performs no root inspection or creation.
        self._root = Path(root).absolute()
        self._authorizer = authorizer
        self._hook: Callable[[str], None] | None = None

    @staticmethod
    def _component(kind: str, leaf: bool = False) -> str:
        if leaf:
            return {
                "features": "dataset.feature",
                "labels": "dataset.label",
                "manifests": "dataset.manifest",
            }[kind]
        return f"dataset.{kind}"

    @staticmethod
    def _containment(code: str, component: str) -> StorageContainmentError:
        return StorageContainmentError(code, component)

    def _call_hook(self, name: str) -> None:
        if self._hook is not None:
            self._hook(name)

    @staticmethod
    def _snapshot(fd: int) -> tuple[int, int, int]:
        value = os.fstat(fd)
        return value.st_dev, value.st_ino, stat.S_IFMT(value.st_mode)

    @staticmethod
    def _snapshot_at(parent_fd: int, name: str) -> tuple[int, int, int]:
        value = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        return value.st_dev, value.st_ino, stat.S_IFMT(value.st_mode)

    @staticmethod
    def _require_capabilities() -> None:
        def callable_attribute(module: object, name: str) -> bool:
            return callable(getattr(module, name, None))

        def has_parameters(name: str, *parameters: str) -> bool:
            function = getattr(os, name, None)
            if not callable(function):
                return False
            try:
                available = inspect.signature(function).parameters
            except (TypeError, ValueError):
                return False
            return set(parameters) <= available.keys()

        def supports_dir_fd(name: str) -> bool:
            function = getattr(os, name, None)
            return callable(function) and function in getattr(os, "supports_dir_fd", ())

        def supports_follow_symlinks(name: str) -> bool:
            function = getattr(os, name, None)
            return callable(function) and function in getattr(os, "supports_follow_symlinks", ())

        required = (
            (fcntl is not None and callable(getattr(fcntl, "flock", None)), "fcntl.flock"),
            (fcntl is not None and hasattr(fcntl, "LOCK_SH"), "fcntl.LOCK_SH"),
            (fcntl is not None and hasattr(fcntl, "LOCK_EX"), "fcntl.LOCK_EX"),
            (hasattr(os, "O_RDONLY"), "os.O_RDONLY"),
            (hasattr(os, "O_WRONLY"), "os.O_WRONLY"),
            (hasattr(os, "O_CREAT"), "os.O_CREAT"),
            (hasattr(os, "O_EXCL"), "os.O_EXCL"),
            (hasattr(os, "O_NOFOLLOW"), "os.O_NOFOLLOW"),
            (hasattr(os, "O_DIRECTORY"), "os.O_DIRECTORY"),
            (
                callable_attribute(os, "open")
                and supports_dir_fd("open")
                and has_parameters("open", "dir_fd"),
                "os.open.dir_fd",
            ),
            (
                callable_attribute(os, "stat")
                and supports_dir_fd("stat")
                and supports_follow_symlinks("stat")
                and has_parameters("stat", "dir_fd", "follow_symlinks"),
                "os.stat.dir_fd.follow_symlinks",
            ),
            (
                callable_attribute(os, "mkdir")
                and supports_dir_fd("mkdir")
                and has_parameters("mkdir", "dir_fd"),
                "os.mkdir.dir_fd",
            ),
            (
                callable_attribute(os, "unlink")
                and supports_dir_fd("unlink")
                and has_parameters("unlink", "dir_fd"),
                "os.unlink.dir_fd",
            ),
            (
                callable_attribute(os, "link")
                and supports_dir_fd("link")
                and supports_follow_symlinks("link")
                and has_parameters("link", "src_dir_fd", "dst_dir_fd", "follow_symlinks"),
                "os.link.dir_fd.follow_symlinks",
            ),
            (callable_attribute(os, "read"), "os.read"),
            (callable_attribute(os, "write"), "os.write"),
            (callable_attribute(os, "close"), "os.close"),
            (callable_attribute(os, "fstat"), "os.fstat"),
            (callable_attribute(os, "fsync"), "os.fsync"),
            (callable(getattr(stat, "S_IFMT", None)), "fstat.file_type"),
            (hasattr(stat, "S_IFREG"), "fstat.regular"),
            (hasattr(stat, "S_IFDIR"), "fstat.directory"),
        )
        for available, capability in required:
            if not available:
                raise StorageCapabilityError(capability)

    @staticmethod
    def _validate_kind(kind: str) -> None:
        if kind not in DatasetStore._KINDS:
            raise ValueError("unknown dataset namespace")

    def _allow(self, *, season: int, kind: str, name: str) -> None:
        readers = {
            "features": "dataset.features",
            "labels": "dataset.labels",
            "manifests": "dataset.schema",
        }
        self._authorizer.require_read(
            season=season, reader=readers[kind], resource=f"{kind}/{season}/{name}"
        )

    def _root_parts(self) -> tuple[bool, tuple[str, ...]]:
        path = self._root
        return path.is_absolute(), tuple(
            part for part in path.parts if part not in {path.anchor, "."}
        )

    def _open_directory(
        self,
        parent_fd: int,
        name: str,
        component: str,
        *,
        create: bool,
        hook: str | None = None,
    ) -> tuple[int, tuple[int, int, int]]:
        try:
            before = self._snapshot_at(parent_fd, name)
        except FileNotFoundError:
            if not create:
                raise
            try:
                os.mkdir(name, 0o700, dir_fd=parent_fd)
            except FileExistsError as error:
                raise self._containment("STORAGE_CREATE_COLLISION", component) from error
            before = self._snapshot_at(parent_fd, name)
        if before[2] != stat.S_IFDIR:
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component)
        if hook is not None:
            self._call_hook(hook)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        except OSError as error:
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component) from error
        after = self._snapshot(fd)
        if after != before:
            os.close(fd)
            raise self._containment("STORAGE_ENTRY_CHANGED", component)
        return fd, after

    @contextmanager
    def _namespace(self, kind: str, season: int, *, create: bool):
        self._validate_kind(kind)
        _validate_season(season)
        absolute, root_parts = self._root_parts()
        anchor = os.open("/" if absolute else ".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        root_fd = anchor
        kind_fd = season_fd = -1
        try:
            root_snapshot = self._snapshot(anchor)
            for part in root_parts:
                next_fd, root_snapshot = self._open_directory(
                    root_fd, part, "dataset.root", create=create
                )
                if root_fd != anchor:
                    os.close(root_fd)
                root_fd = next_fd
            kind_fd, kind_snapshot = self._open_directory(
                root_fd,
                kind,
                self._component(kind),
                create=create,
                hook="after_dataset_root_pin_before_kind_open",
            )
            season_fd, season_snapshot = self._open_directory(
                kind_fd,
                str(season),
                "dataset.season",
                create=create,
                hook="after_dataset_kind_pin_before_season_open",
            )
            yield root_fd, root_snapshot, kind_fd, kind_snapshot, season_fd, season_snapshot
        finally:
            if season_fd >= 0:
                os.close(season_fd)
            if kind_fd >= 0:
                os.close(kind_fd)
            if root_fd != anchor:
                os.close(root_fd)
            os.close(anchor)

    def _check_drift(
        self,
        kind: str,
        season: int,
        snapshots: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    ) -> None:
        self._call_hook("before_dataset_root_kind_season_drift_check")
        try:
            with self._namespace(kind, season, create=False) as values:
                current = (values[1], values[3], values[5])
        except (FileNotFoundError, StorageContainmentError) as error:
            paths = (
                (self._root, snapshots[0], "dataset.root"),
                (self._root / kind, snapshots[1], self._component(kind)),
                (self._root / kind / str(season), snapshots[2], "dataset.season"),
            )
            for path, expected, component in paths:
                try:
                    value = path.lstat()
                except OSError:
                    raise self._containment("STORAGE_FINAL_DRIFT", component) from error
                observed = (value.st_dev, value.st_ino, stat.S_IFMT(value.st_mode))
                if observed != expected:
                    raise self._containment("STORAGE_FINAL_DRIFT", component) from error
            raise self._containment("STORAGE_FINAL_DRIFT", "dataset.root") from error
        for expected, observed, component in zip(
            snapshots,
            current,
            ("dataset.root", self._component(kind), "dataset.season"),
            strict=True,
        ):
            if expected != observed:
                raise self._containment("STORAGE_FINAL_DRIFT", component)

    @staticmethod
    def _read_descriptor(fd: int) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)

    @staticmethod
    def _write_descriptor(fd: int, payload: bytes) -> None:
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("dataset write did not complete")
            view = view[written:]

    def _open_leaf(self, season_fd: int, kind: str, name: str) -> tuple[int, tuple[int, int, int]]:
        component = self._component(kind, leaf=True)
        before = self._snapshot_at(season_fd, name)
        if before[2] != stat.S_IFREG:
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component)
        self._call_hook("after_dataset_season_pin_before_leaf_open")
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=season_fd)
        except OSError as error:
            raise self._containment("STORAGE_ENTRY_TYPE_INVALID", component) from error
        after = self._snapshot(fd)
        if after != before:
            os.close(fd)
            raise self._containment("STORAGE_ENTRY_CHANGED", component)
        return fd, after

    @staticmethod
    def _unlink_if_snapshot(parent_fd: int, name: str, expected: tuple[int, int, int]) -> None:
        try:
            if DatasetStore._snapshot_at(parent_fd, name) == expected:
                os.unlink(name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass

    def _require_leaf_identity(
        self,
        season_fd: int,
        kind: str,
        name: str,
        expected: tuple[int, int, int],
    ) -> None:
        try:
            current = self._snapshot_at(season_fd, name)
        except OSError as error:
            raise self._containment(
                "STORAGE_ENTRY_CHANGED", self._component(kind, leaf=True)
            ) from error
        if current != expected or current[2] != stat.S_IFREG:
            raise self._containment("STORAGE_ENTRY_CHANGED", self._component(kind, leaf=True))

    def _read_artifact(self, kind: str, season: int, name: str) -> bytes:
        with self._namespace(kind, season, create=False) as values:
            root_fd, root_snapshot, kind_fd, kind_snapshot, season_fd, season_snapshot = values
            del root_fd, kind_fd
            leaf_fd, _ = self._open_leaf(season_fd, kind, name)
            try:
                fcntl.flock(leaf_fd, fcntl.LOCK_SH)
                self._call_hook("after_dataset_leaf_pin_before_read_or_hash")
                data = self._read_descriptor(leaf_fd)
            finally:
                os.close(leaf_fd)
            self._check_drift(kind, season, (root_snapshot, kind_snapshot, season_snapshot))
            return data

    def _write_new(self, kind: str, season: int, name: str, payload: bytes) -> Path:
        if not isinstance(payload, bytes):
            raise TypeError("dataset payload must be bytes")
        self._validate_kind(kind)
        _validate_season(season)
        _validate_name(name)
        self._require_capabilities()
        with self._namespace(kind, season, create=True) as values:
            root_fd, root_snapshot, kind_fd, kind_snapshot, season_fd, season_snapshot = values
            del root_fd, kind_fd
            temporary = f".{name}.{secrets.token_hex(8)}.tmp"
            descriptor = -1
            temporary_snapshot: tuple[int, int, int] | None = None
            published_snapshot: tuple[int, int, int] | None = None
            try:
                try:
                    descriptor = os.open(
                        temporary,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=season_fd,
                    )
                except FileExistsError as error:
                    raise self._containment(
                        "STORAGE_CREATE_COLLISION", self._component(kind, leaf=True)
                    ) from error
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                    self._write_descriptor(descriptor, payload)
                    os.fsync(descriptor)
                    temporary_snapshot = self._snapshot(descriptor)
                    if temporary_snapshot[2] != stat.S_IFREG:
                        raise self._containment(
                            "STORAGE_ENTRY_TYPE_INVALID", self._component(kind, leaf=True)
                        )
                    self._call_hook("before_dataset_leaf_publish")
                    self._require_leaf_identity(season_fd, kind, temporary, temporary_snapshot)
                    try:
                        os.link(
                            temporary,
                            name,
                            src_dir_fd=season_fd,
                            dst_dir_fd=season_fd,
                            follow_symlinks=False,
                        )
                    except FileExistsError as error:
                        raise self._containment(
                            "STORAGE_CREATE_COLLISION", self._component(kind, leaf=True)
                        ) from error
                    published_snapshot = temporary_snapshot
                    try:
                        final_snapshot = self._snapshot_at(season_fd, name)
                    except OSError as error:
                        raise self._containment(
                            "STORAGE_ENTRY_CHANGED", self._component(kind, leaf=True)
                        ) from error
                    if final_snapshot != temporary_snapshot or final_snapshot[2] != stat.S_IFREG:
                        self._unlink_if_snapshot(season_fd, name, final_snapshot)
                        published_snapshot = None
                        raise self._containment(
                            "STORAGE_ENTRY_CHANGED", self._component(kind, leaf=True)
                        )
                    os.fsync(season_fd)
                finally:
                    os.close(descriptor)
                    descriptor = -1
            except Exception:
                if published_snapshot is not None:
                    self._unlink_if_snapshot(season_fd, name, published_snapshot)
                raise
            finally:
                if temporary_snapshot is not None:
                    self._unlink_if_snapshot(season_fd, temporary, temporary_snapshot)
            try:
                self._call_hook("before_dataset_path_or_manifest_return")
                self._check_drift(kind, season, (root_snapshot, kind_snapshot, season_snapshot))
            except Exception:
                if published_snapshot is not None:
                    self._unlink_if_snapshot(season_fd, name, published_snapshot)
                raise
            return self._root / kind / str(season) / name

    def write_features(self, *, season: int, name: str, payload: bytes) -> Path:
        return self._write_new("features", season, name, payload)

    def write_labels(self, *, season: int, name: str, payload: bytes) -> Path:
        return self._write_new("labels", season, name, payload)

    def _read(self, kind: str, season: int, name: str) -> bytes:
        self._validate_kind(kind)
        _validate_season(season)
        _validate_name(name)
        self._allow(season=season, kind=kind, name=name)
        self._require_capabilities()
        return self._read_artifact(kind, season, name)

    def read_features(self, *, season: int, name: str) -> bytes:
        return self._read("features", season, name)

    def read_labels(self, *, season: int, name: str) -> bytes:
        return self._read("labels", season, name)

    @staticmethod
    def _artifact_name(descriptor: Mapping[str, Any]) -> str:
        name = descriptor.get("name")
        if not isinstance(name, str):
            raise TypeError("dataset artifact descriptor requires a filename")
        _validate_name(name)
        return name

    @staticmethod
    def _validate_manifest_inputs(
        season: int,
        schema: Mapping[str, Any],
        population: Mapping[str, Any],
        features: Mapping[str, Any],
        labels: Mapping[str, Any] | None,
        observation_ids: Sequence[str],
        game_type_hash: str,
    ) -> tuple[str, str | None, tuple[str, ...]]:
        _validate_season(season)
        if (
            not isinstance(schema, Mapping)
            or not isinstance(population, Mapping)
            or not isinstance(features, Mapping)
        ):
            raise TypeError("dataset manifest inputs must be mappings")
        if labels is not None and not isinstance(labels, Mapping):
            raise TypeError("dataset manifest labels must be a mapping")
        feature_name = DatasetStore._artifact_name(features)
        label_name = DatasetStore._artifact_name(labels) if labels is not None else None
        observations = tuple(observation_ids)
        if (
            not observations
            or len(set(observations)) != len(observations)
            or any(not item for item in observations)
        ):
            raise ValueError("dataset manifest requires unique observation provenance")
        if not _is_digest(game_type_hash):
            raise ValueError("dataset manifest hashes must be lowercase SHA-256 digests")
        return feature_name, label_name, observations

    def _committed_artifact(self, kind: str, season: int, name: str) -> tuple[str, str]:
        data = self._read_artifact(kind, season, name)
        return f"{kind}/{season}/{name}", sha256(data).hexdigest()

    def make_manifest(
        self,
        *,
        season: int,
        schema: Mapping[str, Any],
        population: Mapping[str, Any],
        features: Mapping[str, Any],
        labels: Mapping[str, Any] | None,
        observation_ids: Sequence[str],
        game_type_hash: str,
    ) -> DatasetManifest:
        feature_name, label_name, observations = self._validate_manifest_inputs(
            season, schema, population, features, labels, observation_ids, game_type_hash
        )
        self._allow(season=season, kind="features", name=feature_name)
        if label_name is not None:
            self._allow(season=season, kind="labels", name=label_name)
        self._require_capabilities()
        feature_uri, feature_hash = self._committed_artifact("features", season, feature_name)
        if label_name is None:
            label_uri, label_hash = None, None
        else:
            label_uri, label_hash = self._committed_artifact("labels", season, label_name)
        schema_hash = sha256_hex(schema)
        population_hash = sha256_hex(population)
        version = _manifest_version(
            season=season,
            schema_hash=schema_hash,
            population_hash=population_hash,
            feature_hash=feature_hash,
            label_hash=label_hash,
            observation_ids=observations,
            game_type_hash=game_type_hash,
        )
        return DatasetManifest(
            season=season,
            schema_hash=schema_hash,
            population_hash=population_hash,
            feature_hash=feature_hash,
            label_hash=label_hash,
            observation_ids=observations,
            game_type_hash=game_type_hash,
            version=version,
            feature_uri=feature_uri,
            label_uri=label_uri,
        )

    def _manifest_artifacts(self, manifest: DatasetManifest) -> tuple[tuple[str, str, str], ...]:
        artifacts: list[tuple[str, str, str]] = []
        for kind, uri, expected_hash in (
            ("features", manifest.feature_uri, manifest.feature_hash),
            ("labels", manifest.label_uri, manifest.label_hash),
        ):
            if uri is None:
                continue
            if expected_hash is None:
                raise ValueError("dataset manifest artifact hash is missing")
            uri_path = PurePosixPath(uri)
            if len(uri_path.parts) != 3 or uri_path.parts[:2] != (kind, str(manifest.season)):
                raise ValueError("dataset manifest artifact is not in its season namespace")
            _validate_name(uri_path.name)
            artifacts.append((kind, uri_path.name, expected_hash))
        return tuple(artifacts)

    @contextmanager
    def _pinned_manifest_artifacts(
        self, manifest: DatasetManifest, artifacts: Sequence[tuple[str, str, str]]
    ):
        with ExitStack() as stack:
            pinned: list[
                tuple[
                    str,
                    str,
                    int,
                    tuple[int, int, int],
                    int,
                    tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
                ]
            ] = []
            for kind, name, expected_hash in artifacts:
                values = stack.enter_context(self._namespace(kind, manifest.season, create=False))
                root_fd, root_snapshot, kind_fd, kind_snapshot, season_fd, season_snapshot = values
                del root_fd, kind_fd
                leaf_fd, leaf_snapshot = self._open_leaf(season_fd, kind, name)
                stack.callback(os.close, leaf_fd)
                fcntl.flock(leaf_fd, fcntl.LOCK_SH)
                self._call_hook("before_dataset_manifest_artifact_verify")
                digest = sha256(self._read_descriptor(leaf_fd)).hexdigest()
                if digest != expected_hash:
                    raise ValueError(
                        "dataset manifest artifact digest does not match committed bytes"
                    )
                pinned.append(
                    (
                        kind,
                        name,
                        leaf_fd,
                        leaf_snapshot,
                        season_fd,
                        (root_snapshot, kind_snapshot, season_snapshot),
                    )
                )
            yield tuple(pinned)

    def _check_pinned_manifest_artifacts(
        self,
        pinned: Sequence[
            tuple[
                str,
                str,
                int,
                tuple[int, int, int],
                int,
                tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
            ]
        ],
        season: int,
    ) -> None:
        for kind, name, _, leaf_snapshot, season_fd, snapshots in pinned:
            self._require_leaf_identity(season_fd, kind, name, leaf_snapshot)
            self._check_drift(kind, season, snapshots)

    def _remove_manifest(self, manifest: DatasetManifest) -> None:
        name = f"{manifest.version}.json"
        with self._namespace("manifests", manifest.season, create=False) as values:
            season_fd = values[4]
            try:
                snapshot = self._snapshot_at(season_fd, name)
            except FileNotFoundError:
                return
            self._unlink_if_snapshot(season_fd, name, snapshot)

    def write_manifest(self, manifest: DatasetManifest) -> Path:
        if not isinstance(manifest, DatasetManifest):
            raise TypeError("dataset manifest must be a DatasetManifest")
        artifacts = self._manifest_artifacts(manifest)
        for kind, name, _ in artifacts:
            self._allow(season=manifest.season, kind=kind, name=name)
        self._require_capabilities()
        with self._pinned_manifest_artifacts(manifest, artifacts) as pinned:
            self._call_hook("after_dataset_manifest_artifact_verify_before_manifest_publish")
            self._check_pinned_manifest_artifacts(pinned, manifest.season)
            path = self._write_new(
                "manifests",
                manifest.season,
                f"{manifest.version}.json",
                canonical_json(asdict(manifest)),
            )
            try:
                self._check_pinned_manifest_artifacts(pinned, manifest.season)
            except Exception:
                self._remove_manifest(manifest)
                raise
            return path

    def read_manifest(self, *, season: int, name: str) -> bytes:
        return self._read("manifests", season, name)
