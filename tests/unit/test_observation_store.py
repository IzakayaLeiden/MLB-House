import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest

from mlb_predictor.data import collector
from mlb_predictor.data.collector import (
    AppendOnlyObservationStore,
)
from mlb_predictor.data.collector import (
    TransportResponse as VaultTransportResponse,
)
from mlb_predictor.data.store import ObservationStore, ObservationStoreError
from mlb_predictor.data.version import canonical_json as canonical_observation_json
from mlb_predictor.data.version import sha256_hex
from mlb_predictor.errors import StorageCapabilityError, StorageContainmentError
from mlb_predictor.mlb.endpoints import canonical_json, request_hash

FETCHED_AT = datetime(2025, 4, 1, 17, tzinfo=UTC)
PARAMS = {"date": "2025-04-01"}


def _append(store: ObservationStore, payload: object, fetched_at: datetime = FETCHED_AT):
    return store.append(
        endpoint="schedule",
        params=PARAMS,
        status=200,
        headers={"X-Source": "stats-api"},
        payload=payload,
        fetched_at=fetched_at,
    )


def _track_store_descriptors(monkeypatch) -> set[int]:
    open_fds: set[int] = set()
    real_open = collector.os.open
    real_close = collector.os.close

    def track_open(*args, **kwargs) -> int:
        fd = real_open(*args, **kwargs)
        open_fds.add(fd)
        return fd

    def track_close(fd: int) -> None:
        open_fds.discard(fd)
        real_close(fd)

    monkeypatch.setattr(collector.os, "open", track_open)
    supported_dir_fd = set(collector.os.supports_dir_fd)
    supported_dir_fd.discard(real_open)
    supported_dir_fd.add(track_open)
    monkeypatch.setattr(collector.os, "supports_dir_fd", supported_dir_fd)
    monkeypatch.setattr(collector.os, "close", track_close)
    return open_fds


def test_append_keeps_changing_observations_and_a_separate_request_cache(tmp_path) -> None:
    store = ObservationStore(tmp_path)
    first = _append(store, {"dates": [], "version": 1})
    second = _append(
        store,
        {"version": 2, "dates": []},
        fetched_at=FETCHED_AT + timedelta(seconds=1),
    )

    assert first.request_hash == second.request_hash
    assert first.observation_id != second.observation_id
    assert first.content_path != second.content_path
    assert first.content_path.read_bytes() == canonical_json({"dates": [], "version": 1})
    assert second.content_path.read_bytes() == canonical_json({"dates": [], "version": 2})
    cache_path = tmp_path / "request-cache" / first.request_hash / f"{first.content_hash}.json"
    assert cache_path.read_bytes() == first.content_path.read_bytes()
    assert cache_path != first.content_path


def test_identical_append_is_idempotent_and_immutable_cache_collisions_fail(tmp_path) -> None:
    store = ObservationStore(tmp_path)
    first = _append(store, {"dates": []})
    repeated = _append(store, {"dates": []})

    assert repeated == first
    assert list((tmp_path / "observations" / first.request_hash).iterdir()) == [first.content_path]
    with pytest.raises(ObservationStoreError, match="immutable path collision"):
        store.cache_response(
            request_hash_value="collision",
            content_hash="same-hash",
            content=b'{"first":true}',
        )
        store.cache_response(
            request_hash_value="collision",
            content_hash="same-hash",
            content=b'{"second":true}',
        )


def test_append_only_vault_preserves_duplicate_attempts_and_rebuilds_index(tmp_path) -> None:
    store = AppendOnlyObservationStore(tmp_path / "vault")
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )
    repeated = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=VaultTransportResponse(
            status=200, headers={"X-Attempt-Metadata": "second"}, body=b'{"dates":[]}'
        ),
        fetched_at=FETCHED_AT,
    )
    assert repeated.observation_id != observation.observation_id
    assert repeated.attempt_id != observation.attempt_id

    (tmp_path / "vault" / "index.jsonl").write_bytes(b"corrupted\n")
    store.rebuild_index()
    assert (tmp_path / "vault" / "index.jsonl").read_bytes() == b"".join(
        canonical_observation_json(record) + b"\n"
        for record in sorted((observation, repeated), key=lambda item: item.observation_id)
    )
    with pytest.raises(ValueError, match="canonical request digest"):
        store.append(
            request_key="f" * 64,
            endpoint="schedule",
            params=PARAMS,
            response=response,
            fetched_at=FETCHED_AT,
        )


def test_append_only_vault_rejects_canonical_receipt_path_tampering_and_symlink_escape(
    tmp_path,
) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )
    receipt = root / observation.raw_path.replace(".bin", ".json")
    tampered = json.loads(receipt.read_bytes())
    tampered["raw_path"] = "raw/../../outside.bin"
    receipt.write_bytes(canonical_observation_json(tampered))
    with pytest.raises(RuntimeError, match="receipt path does not match identity"):
        store.rebuild_index()

    receipt.write_bytes(canonical_observation_json(observation))
    request_dir = root / "raw" / request_key
    escaped = tmp_path / "escaped"
    escaped.mkdir()
    request_dir.rename(tmp_path / "original-request")
    request_dir.symlink_to(escaped, target_is_directory=True)
    with pytest.raises(
        StorageContainmentError, match="STORAGE_ENTRY_TYPE_INVALID component=observation.request"
    ):
        store.rebuild_index()


def test_append_only_vault_serializes_concurrent_append_and_rebuild(tmp_path) -> None:
    root = tmp_path / "vault"
    root.mkdir()
    (root / ".lock").touch(mode=0o600)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})

    def append() -> str:
        store = AppendOnlyObservationStore(root)
        observation = store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
            fetched_at=FETCHED_AT,
        )
        store.rebuild_index()
        return observation.observation_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        observation_ids = list(pool.map(lambda _: append(), range(16)))
    assert len(set(observation_ids)) == 16
    AppendOnlyObservationStore(root).rebuild_index()
    lines = (root / "index.jsonl").read_bytes().splitlines()
    assert len(lines) == 16
    assert {json.loads(line)["observation_id"] for line in lines} == set(observation_ids)


def test_request_and_content_hashes_use_canonical_json(tmp_path) -> None:
    store = ObservationStore(tmp_path)
    payload = {"z": [2, 1], "a": {"b": True}}
    observation = _append(store, payload)
    canonical_payload = b'{"a":{"b":true},"z":[2,1]}'

    assert canonical_json(payload) == canonical_payload
    assert observation.content_hash == sha256(canonical_payload).hexdigest()
    assert observation.request_hash == request_hash("schedule", PARAMS)
    assert observation.index_path.read_bytes() == canonical_json(
        {
            "content_hash": observation.content_hash,
            "content_uri": observation.content_path.relative_to(tmp_path).as_posix(),
            "endpoint": "schedule",
            "fetched_at": FETCHED_AT.isoformat(),
            "fetched_at_ns": 1_743_526_800_000_000_000,
            "headers": {"x-source": "stats-api"},
            "observation_id": observation.observation_id,
            "params": {"date": "2025-04-01", "gameType": "D,F,L,R,W", "sportId": "1"},
            "request_hash": observation.request_hash,
            "source_available_at": None,
            "status": 200,
        }
    )


def test_observation_component_replacement_matrix(tmp_path, monkeypatch) -> None:
    root = tmp_path / "vault"
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})

    def replace_with_directory(path) -> None:
        path.rename(path.with_name(f"{path.name}-original"))
        path.mkdir()

    for hook_name, component in (
        ("after_obs_root_pin_before_lock_open", "observation.root"),
        ("after_obs_lock_pin_before_flock", "observation.lock"),
        ("after_obs_raw_pin_before_request_open", "observation.raw"),
        ("after_obs_request_pin_before_leaf_open", "observation.request"),
    ):
        case_root = tmp_path / hook_name
        case_store = AppendOnlyObservationStore(case_root)
        if component == "observation.root":
            target = case_root
        elif component == "observation.lock":
            target = case_root / ".lock"
        elif component == "observation.raw":
            target = case_root / "raw"
        else:
            target = case_root / "raw" / request_key

        monkeypatch.setattr(
            collector, hook_name, lambda target=target: replace_with_directory(target)
        )
        with pytest.raises(StorageContainmentError, match=component):
            case_store.append(
                request_key=request_key,
                endpoint="schedule",
                params=PARAMS,
                response=response,
                fetched_at=FETCHED_AT,
            )
        monkeypatch.setattr(collector, hook_name, lambda: None)

    store = AppendOnlyObservationStore(root)
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )
    receipt = root / observation.raw_path.replace(".bin", ".json")
    body = root / observation.raw_path

    def replace_receipt() -> None:
        receipt.unlink()
        receipt.write_bytes(b"replacement")

    monkeypatch.setattr(
        collector,
        "after_obs_receipt_pin_before_receipt_read",
        replace_receipt,
    )
    assert store.read_body(observation) == response.body
    monkeypatch.setattr(collector, "after_obs_receipt_pin_before_receipt_read", lambda: None)
    receipt.write_bytes(canonical_observation_json(observation))

    def replace_body() -> None:
        body.unlink()
        body.write_bytes(b"replacement")

    monkeypatch.setattr(
        collector,
        "after_obs_body_pin_before_body_read",
        replace_body,
    )
    assert store.read_body(observation) == response.body


@pytest.mark.parametrize(
    ("hook_name", "temporary_pattern", "rebuild"),
    (
        ("before_obs_body_temp_publish", ".*.bin.*.tmp", False),
        ("before_obs_receipt_temp_publish", ".*.json.*.tmp", False),
        ("before_obs_index_temp_publish", ".index.jsonl.*.tmp", True),
    ),
)
def test_observation_temp_publication_replacement_is_contained_and_releases_resources(
    tmp_path, monkeypatch, hook_name, temporary_pattern, rebuild
) -> None:
    root = tmp_path / hook_name
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    canary = b"temporary-publication-attacker-canary"
    published_path: Path | None = None

    if rebuild:
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=response,
            fetched_at=FETCHED_AT,
        )
        temporary_directory = root
    else:
        temporary_directory = root / "raw" / request_key

    def replace_temporary() -> None:
        nonlocal published_path
        temporary = next(temporary_directory.glob(temporary_pattern))
        published_path = (
            root / "index.jsonl"
            if rebuild
            else temporary_directory / temporary.name[1:].rsplit(".", 2)[0]
        )
        temporary.unlink()
        temporary.write_bytes(canary)

    flock_calls: list[int] = []
    real_flock = collector.fcntl.flock
    open_fds = _track_store_descriptors(monkeypatch)

    def track_flock(fd: int, operation: int) -> None:
        flock_calls.append(operation)
        real_flock(fd, operation)

    monkeypatch.setattr(collector.fcntl, "flock", track_flock)
    monkeypatch.setattr(collector, hook_name, replace_temporary)

    with pytest.raises(
        StorageContainmentError, match="STORAGE_ENTRY_CHANGED component=observation"
    ):
        if rebuild:
            store.rebuild_index()
        else:
            store.append(
                request_key=request_key,
                endpoint="schedule",
                params=PARAMS,
                response=response,
                fetched_at=FETCHED_AT,
            )

    assert flock_calls == [collector.fcntl.LOCK_EX, collector.fcntl.LOCK_UN]
    assert not open_fds
    assert published_path is not None
    assert not published_path.exists() or published_path.read_bytes() != canary

    monkeypatch.setattr(collector, hook_name, lambda: None)
    followup = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT + timedelta(seconds=1),
    )
    assert store.read_body(followup) == response.body
    assert (root / followup.raw_path).read_bytes() != canary
    assert store.read_body(followup) != canary
    if rebuild:
        store.rebuild_index()
        assert canary not in (root / "index.jsonl").read_bytes()
    assert not open_fds


def test_observation_missing_capability_fails_before_root_access(tmp_path, monkeypatch) -> None:
    root = tmp_path / "vault"
    monkeypatch.setattr(
        collector,
        "_require_posix_storage",
        lambda: (_ for _ in ()).throw(StorageCapabilityError("posix_descriptor_relative_storage")),
    )
    monkeypatch.setattr(Path, "mkdir", lambda *_args, **_kwargs: pytest.fail("root accessed"))
    with pytest.raises(StorageCapabilityError, match="STORAGE_CAPABILITY_UNAVAILABLE"):
        AppendOnlyObservationStore(root).rebuild_index()


def test_observation_windows_fails_before_root_access(tmp_path, monkeypatch) -> None:
    root = tmp_path / "vault"
    monkeypatch.setattr(collector, "fcntl", None)
    monkeypatch.setattr(Path, "mkdir", lambda *_args, **_kwargs: pytest.fail("root accessed"))
    with pytest.raises(
        StorageCapabilityError,
        match="STORAGE_CAPABILITY_UNAVAILABLE capability=posix_descriptor_relative_storage",
    ):
        AppendOnlyObservationStore(root).rebuild_index()


def test_observation_resources_balance_and_followup_succeeds(tmp_path, monkeypatch) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    open_fds = _track_store_descriptors(monkeypatch)
    first = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )
    store.rebuild_index()
    assert store.read_body(first) == response.body
    assert not open_fds
    second = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT + timedelta(seconds=1),
    )
    assert store.read_body(second) == response.body


@pytest.mark.parametrize(
    ("capability_attribute", "primitive"),
    (
        ("supports_dir_fd", "open"),
        ("supports_dir_fd", "stat"),
        ("supports_dir_fd", "mkdir"),
        ("supports_dir_fd", "link"),
        ("supports_dir_fd", "unlink"),
        ("supports_follow_symlinks", "stat"),
        ("supports_follow_symlinks", "link"),
        ("supports_fd", "listdir"),
    ),
)
def test_observation_missing_individual_posix_primitive_fails_before_root_access(
    tmp_path, monkeypatch, capability_attribute, primitive
) -> None:
    capabilities = set(getattr(collector.os, capability_attribute))
    capabilities.discard(getattr(collector.os, primitive))
    monkeypatch.setattr(collector.os, capability_attribute, capabilities)
    monkeypatch.setattr(Path, "mkdir", lambda *_args, **_kwargs: pytest.fail("root accessed"))

    with pytest.raises(
        StorageCapabilityError,
        match="STORAGE_CAPABILITY_UNAVAILABLE capability=posix_descriptor_relative_storage",
    ):
        AppendOnlyObservationStore(tmp_path / "vault").rebuild_index()


@pytest.mark.parametrize(
    "primitive",
    (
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
    ),
)
def test_observation_missing_required_os_function_fails_before_root_access(
    tmp_path, monkeypatch, primitive
) -> None:
    monkeypatch.setattr(collector.os, primitive, None)
    monkeypatch.setattr(Path, "mkdir", lambda *_args, **_kwargs: pytest.fail("root accessed"))

    with pytest.raises(
        StorageCapabilityError,
        match="STORAGE_CAPABILITY_UNAVAILABLE capability=posix_descriptor_relative_storage",
    ):
        AppendOnlyObservationStore(tmp_path / "vault").rebuild_index()


def test_observation_missing_flock_fails_before_root_access(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(collector.fcntl, "flock", None)
    monkeypatch.setattr(Path, "mkdir", lambda *_args, **_kwargs: pytest.fail("root accessed"))

    with pytest.raises(
        StorageCapabilityError,
        match="STORAGE_CAPABILITY_UNAVAILABLE capability=posix_descriptor_relative_storage",
    ):
        AppendOnlyObservationStore(tmp_path / "vault").rebuild_index()


def test_observation_rebuild_detects_raw_enumeration_and_index_publish_drift(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
        fetched_at=FETCHED_AT,
    )

    def replace(path: Path) -> None:
        path.rename(path.with_name(f"{path.name}-original"))
        path.mkdir()

    monkeypatch.setattr(collector, "before_obs_raw_enumeration", lambda: replace(root / "raw"))
    with pytest.raises(
        StorageContainmentError, match="STORAGE_ENTRY_CHANGED component=observation.raw"
    ):
        store.rebuild_index()

    monkeypatch.setattr(collector, "before_obs_raw_enumeration", lambda: None)
    monkeypatch.setattr(collector, "before_obs_index_publish", lambda: replace(root))
    with pytest.raises(
        StorageContainmentError, match="STORAGE_FINAL_DRIFT component=observation.root"
    ):
        store.rebuild_index()


def test_observation_return_hook_detects_root_drift(tmp_path, monkeypatch) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})

    def replace_root() -> None:
        root.rename(root.with_name("vault-original"))
        root.mkdir()

    monkeypatch.setattr(collector, "before_obs_return", replace_root)
    with pytest.raises(
        StorageContainmentError, match="STORAGE_FINAL_DRIFT component=observation.root"
    ):
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
            fetched_at=FETCHED_AT,
        )


def test_observation_receipt_and_body_are_each_read_once_from_pinned_descriptors(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    writes: list[bytes] = []
    real_write = collector._write_all

    def canary_write(fd: int, content: bytes) -> None:
        writes.append(content)
        real_write(fd, content)

    monkeypatch.setattr(collector, "_write_all", canary_write)
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )
    assert response.body in writes
    assert canonical_observation_json(observation) in writes
    reads: list[bytes] = []
    real_read = collector._read_fd

    def canary_read(fd: int) -> bytes:
        value = real_read(fd)
        reads.append(value)
        return value

    monkeypatch.setattr(collector, "_read_fd", canary_read)
    assert store.read_body(observation) == response.body
    assert reads == [canonical_observation_json(observation), response.body]


def test_observation_releases_flock_and_descriptors_after_injected_write_failure(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    flock_calls: list[int] = []
    real_flock = collector.fcntl.flock
    real_write_all = collector._write_all
    open_fds = _track_store_descriptors(monkeypatch)

    def canary_flock(fd: int, operation: int) -> None:
        flock_calls.append(operation)
        real_flock(fd, operation)

    monkeypatch.setattr(collector.fcntl, "flock", canary_flock)
    monkeypatch.setattr(
        collector, "_write_all", lambda *_args: (_ for _ in ()).throw(OSError("injected write"))
    )
    with pytest.raises(OSError, match="injected write"):
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
            fetched_at=FETCHED_AT,
        )
    assert flock_calls == [collector.fcntl.LOCK_EX, collector.fcntl.LOCK_UN]
    assert not open_fds

    monkeypatch.setattr(collector, "_write_all", real_write_all)
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
        fetched_at=FETCHED_AT,
    )
    assert store.read_body(observation) == b'{"dates":[]}'
    assert flock_calls == [
        collector.fcntl.LOCK_EX,
        collector.fcntl.LOCK_UN,
        collector.fcntl.LOCK_EX,
        collector.fcntl.LOCK_UN,
        collector.fcntl.LOCK_EX,
        collector.fcntl.LOCK_UN,
    ]


def test_observation_write_failure_preserves_ancestor_drift_and_releases_resources(
    tmp_path, monkeypatch
) -> None:
    parent = tmp_path / "parent"
    root = parent / "vault"
    root.mkdir(parents=True)
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    flock_calls: list[int] = []
    real_flock = collector.fcntl.flock
    real_write_all = collector._write_all
    open_fds = _track_store_descriptors(monkeypatch)

    def canary_flock(fd: int, operation: int) -> None:
        flock_calls.append(operation)
        real_flock(fd, operation)

    def replace_ancestor() -> None:
        parent.rename(tmp_path / "parent-original")
        parent.mkdir()
        (parent / "vault").mkdir()

    monkeypatch.setattr(collector.fcntl, "flock", canary_flock)
    monkeypatch.setattr(collector, "after_obs_root_pin_before_lock_open", replace_ancestor)
    monkeypatch.setattr(
        collector, "_write_all", lambda *_args: (_ for _ in ()).throw(OSError("injected write"))
    )
    with pytest.raises(OSError, match="injected write") as failure:
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
            fetched_at=FETCHED_AT,
        )

    assert any(
        "STORAGE_FINAL_DRIFT component=observation.root" in note for note in failure.value.__notes__
    )
    assert flock_calls == [collector.fcntl.LOCK_EX, collector.fcntl.LOCK_UN]
    assert not open_fds

    monkeypatch.setattr(collector, "_write_all", real_write_all)
    monkeypatch.setattr(collector, "after_obs_root_pin_before_lock_open", lambda: None)
    (parent / "vault").rmdir()
    parent.rmdir()
    (tmp_path / "parent-original").rename(parent)

    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}'),
        fetched_at=FETCHED_AT + timedelta(seconds=1),
    )
    assert store.read_body(observation) == b'{"dates":[]}'
    assert flock_calls == [
        collector.fcntl.LOCK_EX,
        collector.fcntl.LOCK_UN,
        collector.fcntl.LOCK_EX,
        collector.fcntl.LOCK_UN,
        collector.fcntl.LOCK_EX,
        collector.fcntl.LOCK_UN,
    ]
    assert not open_fds


def test_observation_root_components_reject_ancestor_symlink_and_replacement(
    tmp_path, monkeypatch
) -> None:
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})

    escaped = tmp_path / "escaped"
    escaped.mkdir()
    symlink_parent = tmp_path / "symlink-parent"
    symlink_parent.symlink_to(escaped, target_is_directory=True)
    with pytest.raises(
        StorageContainmentError,
        match="STORAGE_ENTRY_TYPE_INVALID component=observation.root",
    ):
        AppendOnlyObservationStore(symlink_parent / "vault").append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=response,
            fetched_at=FETCHED_AT,
        )
    assert not (escaped / "vault").exists()

    parent = tmp_path / "parent"
    root = parent / "vault"
    root.mkdir(parents=True)
    store = AppendOnlyObservationStore(root)

    def replace_ancestor() -> None:
        parent.rename(tmp_path / "parent-original")
        parent.mkdir()
        (parent / "vault").mkdir()

    monkeypatch.setattr(collector, "after_obs_root_pin_before_lock_open", replace_ancestor)
    with pytest.raises(
        StorageContainmentError,
        match="STORAGE_FINAL_DRIFT component=observation.root",
    ):
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=response,
            fetched_at=FETCHED_AT,
        )
    assert not (parent / "vault" / "raw").exists()

    (parent / "vault").rmdir()
    parent.rmdir()
    (tmp_path / "parent-original").rename(parent)
    monkeypatch.setattr(collector, "after_obs_root_pin_before_lock_open", lambda: None)
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT + timedelta(seconds=1),
    )
    assert store.read_body(observation) == response.body


@pytest.mark.parametrize(
    ("rebuild", "hook_name"),
    ((False, "before_obs_return"), (True, "before_obs_index_publish")),
)
def test_observation_lock_replacement_during_body_is_contained_before_unlock(
    tmp_path, monkeypatch, rebuild: bool, hook_name: str
) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )

    flock_calls: list[int] = []
    real_flock = collector.fcntl.flock
    open_fds = _track_store_descriptors(monkeypatch)

    def track_flock(fd: int, operation: int) -> None:
        flock_calls.append(operation)
        real_flock(fd, operation)

    def replace_lock() -> None:
        lock = root / ".lock"
        lock.rename(root / ".lock-original")
        lock.write_bytes(b"replacement")

    monkeypatch.setattr(collector.fcntl, "flock", track_flock)
    monkeypatch.setattr(collector, hook_name, replace_lock)
    with pytest.raises(
        StorageContainmentError,
        match="STORAGE_ENTRY_CHANGED component=observation.lock",
    ):
        if rebuild:
            store.rebuild_index()
        else:
            store.append(
                request_key=request_key,
                endpoint="schedule",
                params=PARAMS,
                response=response,
                fetched_at=FETCHED_AT + timedelta(seconds=1),
            )
    assert flock_calls == [collector.fcntl.LOCK_EX, collector.fcntl.LOCK_UN]
    assert not open_fds

    (root / ".lock").unlink()
    (root / ".lock-original").rename(root / ".lock")
    monkeypatch.setattr(collector, hook_name, lambda: None)
    if rebuild:
        store.rebuild_index()
    else:
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=response,
            fetched_at=FETCHED_AT + timedelta(seconds=2),
        )
    assert not open_fds


def test_observation_lock_replacement_after_flock_is_contained_and_releases_resources(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "vault"
    store = AppendOnlyObservationStore(root)
    request_key = sha256_hex({"endpoint": "schedule", "params": PARAMS})
    response = VaultTransportResponse(status=200, headers={}, body=b'{"dates":[]}')
    store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT,
    )

    flock_calls: list[int] = []
    real_flock = collector.fcntl.flock
    open_fds = _track_store_descriptors(monkeypatch)

    def track_flock(fd: int, operation: int) -> None:
        flock_calls.append(operation)
        real_flock(fd, operation)

    def replace_lock() -> None:
        lock = root / ".lock"
        lock.rename(root / ".lock-original")
        lock.write_bytes(b"replacement")

    monkeypatch.setattr(collector.fcntl, "flock", track_flock)
    monkeypatch.setattr(collector, "after_obs_lock_flock_before_yield", replace_lock)
    with pytest.raises(
        StorageContainmentError,
        match="STORAGE_ENTRY_CHANGED component=observation.lock",
    ):
        store.append(
            request_key=request_key,
            endpoint="schedule",
            params=PARAMS,
            response=response,
            fetched_at=FETCHED_AT + timedelta(seconds=1),
        )
    assert flock_calls == [collector.fcntl.LOCK_EX, collector.fcntl.LOCK_UN]
    assert not open_fds

    (root / ".lock").unlink()
    (root / ".lock-original").rename(root / ".lock")
    monkeypatch.setattr(collector, "after_obs_lock_flock_before_yield", lambda: None)
    observation = store.append(
        request_key=request_key,
        endpoint="schedule",
        params=PARAMS,
        response=response,
        fetched_at=FETCHED_AT + timedelta(seconds=2),
    )
    assert store.read_body(observation) == response.body
    assert not open_fds
