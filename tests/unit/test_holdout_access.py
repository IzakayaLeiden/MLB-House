from datetime import UTC, datetime

import pytest

from mlb_predictor.data import dataset as dataset_module
from mlb_predictor.data.collector import (
    AppendOnlyCollector,
    AppendOnlyObservationStore,
    TransportResponse,
)
from mlb_predictor.data.dataset import DatasetStore
from mlb_predictor.errors import StorageCapabilityError, StorageContainmentError


class Deny2025Reads:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str, str]] = []

    def require_read(self, *, season: int, reader: str, resource: str) -> None:
        self.calls.append((season, reader, resource))
        if season == 2025:
            raise PermissionError(f"holdout capability required for {resource}")


class AllowReads:
    def require_read(self, *, season: int, reader: str, resource: str) -> None:
        del season, reader, resource


def test_ac6_dataset_constructor_is_side_effect_free_and_invalid_reads_are_not_authorized(tmp_path):
    authorizer = Deny2025Reads()
    root = tmp_path / "missing" / "datasets"

    store = DatasetStore(root, authorizer)

    assert not root.exists()
    with pytest.raises(ValueError, match="single filename"):
        store.read_features(season=2025, name="../escape.bin")
    assert authorizer.calls == []
    assert not root.exists()


class UnexpectedTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []

    def fetch(self, *, endpoint: str, params: dict[str, str]) -> TransportResponse:
        self.calls.append((endpoint, params))
        raise AssertionError("transport must not be reached before holdout authorization")


def test_2025_api_denial_happens_before_transport_raw_or_cache_access(tmp_path):
    authorizer = Deny2025Reads()
    transport = UnexpectedTransport()
    vault = tmp_path / "vault"
    collector = AppendOnlyCollector(
        transport=transport,
        store=AppendOnlyObservationStore(vault),
        authorizer=authorizer,
        clock=lambda: datetime(2025, 1, 1, tzinfo=UTC),
    )

    with pytest.raises(PermissionError, match="holdout capability required"):
        collector.collect(season=2025, endpoint="schedule", params={"sportId": "1"})

    assert authorizer.calls == [(2025, "collector.transport", "api:schedule")]
    assert transport.calls == []
    assert not (vault / "raw").exists()
    assert not (vault / "request-cache").exists()
    assert not (vault / "processed").exists()
    assert not (vault / "count").exists()


@pytest.mark.parametrize(
    ("method", "reader", "name"),
    [
        ("read_features", "dataset.features", "features.bin"),
        ("read_labels", "dataset.labels", "labels.bin"),
        ("read_manifest", "dataset.schema", "manifest.json"),
    ],
)
def test_2025_dataset_public_reads_authorize_before_any_filesystem_io(
    tmp_path, monkeypatch, method, reader, name
):
    authorizer = Deny2025Reads()
    store = DatasetStore(tmp_path / "datasets", authorizer)
    filesystem_calls: list[object] = []

    def fail_filesystem_io(*args, **kwargs):
        del args, kwargs
        filesystem_calls.append(object())
        raise AssertionError("filesystem access must follow holdout authorization")

    monkeypatch.setattr(dataset_module.os, "open", fail_filesystem_io)

    with pytest.raises(PermissionError, match="holdout capability required"):
        getattr(store, method)(season=2025, name=name)

    kind = "manifests" if method == "read_manifest" else reader.removeprefix("dataset.")
    assert authorizer.calls == [(2025, reader, f"{kind}/2025/{name}")]
    assert filesystem_calls == []


@pytest.mark.parametrize(
    ("module_name", "attribute", "capability"),
    [
        ("fcntl", "flock", "fcntl.flock"),
        ("os", "open", "os.open.dir_fd"),
        ("os", "stat", "os.stat.dir_fd.follow_symlinks"),
        ("os", "mkdir", "os.mkdir.dir_fd"),
        ("os", "unlink", "os.unlink.dir_fd"),
        ("os", "read", "os.read"),
        ("os", "close", "os.close"),
        ("os", "fstat", "os.fstat"),
        ("os", "write", "os.write"),
        ("os", "fsync", "os.fsync"),
        ("os", "link", "os.link.dir_fd.follow_symlinks"),
    ],
)
def test_dataset_missing_primitive_capability_fails_before_root_access(
    tmp_path, monkeypatch, module_name, attribute, capability
):
    root = tmp_path / "missing" / "datasets"
    store = DatasetStore(root, AllowReads())

    def fail_namespace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("root access must follow capability probing")
        yield

    monkeypatch.setattr(getattr(dataset_module, module_name), attribute, None)
    monkeypatch.setattr(store, "_namespace", fail_namespace)

    with pytest.raises(StorageCapabilityError, match=rf"capability={capability}"):
        store.write_features(season=2024, name="features.bin", payload=b"features")

    if attribute != "stat":
        assert not root.exists()


def test_dataset_windows_fails_before_root_access(tmp_path, monkeypatch):
    root = tmp_path / "missing" / "datasets"
    store = DatasetStore(root, AllowReads())

    def fail_namespace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("root access must follow capability probing")
        yield

    monkeypatch.setattr(dataset_module, "fcntl", None)
    monkeypatch.setattr(store, "_namespace", fail_namespace)

    with pytest.raises(StorageCapabilityError, match=r"capability=fcntl.flock"):
        store.read_features(season=2024, name="features.bin")

    assert not root.exists()


def test_dataset_absent_namespace_create_collision_is_not_adopted(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    store = DatasetStore(root, AllowReads())
    original_mkdir = dataset_module.os.mkdir

    def collide_features(name, mode=0o777, *, dir_fd=None):
        if name == "features":
            raise FileExistsError(name)
        return original_mkdir(name, mode, dir_fd=dir_fd)

    monkeypatch.setattr(dataset_module.os, "mkdir", collide_features)
    monkeypatch.setattr(
        dataset_module.os,
        "supports_dir_fd",
        (*dataset_module.os.supports_dir_fd, collide_features),
    )

    with pytest.raises(
        StorageContainmentError,
        match=r"STORAGE_CREATE_COLLISION component=dataset.features",
    ):
        store.write_features(season=2024, name="features.bin", payload=b"features")

    assert not (root / "features").exists()
