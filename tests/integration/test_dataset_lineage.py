from datetime import UTC, date, datetime, timedelta

import pytest

from mlb_predictor.contracts import (
    FeatureSnapshot,
    GameStatus,
    PopulationGame,
    PopulationSnapshot,
)
from mlb_predictor.data import dataset as dataset_module
from mlb_predictor.data.dataset import DatasetStore
from mlb_predictor.errors import (
    PopulationFeatureBoundaryError,
    StorageContainmentError,
    TimestampError,
)


class AllowReads:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str, str]] = []

    def require_read(self, *, season: int, reader: str, resource: str) -> None:
        self.calls.append((season, reader, resource))


def test_manifest_verification_uses_exact_authorization_tuples(tmp_path):
    authorizer = AllowReads()
    store = DatasetStore(tmp_path / "dataset", authorizer)
    store.write_features(season=2024, name="features.bin", payload=b"feature-bytes")
    store.write_labels(season=2024, name="labels.bin", payload=b"label-bytes")

    manifest = store.make_manifest(
        season=2024,
        schema={"columns": ["x"]},
        population={"games": []},
        features={"name": "features.bin"},
        labels={"name": "labels.bin"},
        observation_ids=("observation-1",),
        game_type_hash="a" * 64,
    )

    assert authorizer.calls == [
        (2024, "dataset.features", "features/2024/features.bin"),
        (2024, "dataset.labels", "labels/2024/labels.bin"),
    ]

    authorizer.calls.clear()
    store.write_manifest(manifest)

    assert authorizer.calls == [
        (2024, "dataset.features", "features/2024/features.bin"),
        (2024, "dataset.labels", "labels/2024/labels.bin"),
    ]


def test_dataset_returned_paths_are_informational_and_store_reads_are_authoritative(tmp_path):
    root = tmp_path / "dataset"
    store = DatasetStore(root, AllowReads())

    returned = store.write_features(season=2024, name="game.bin", payload=b"feature-bytes")
    returned.write_bytes(b"canary-replacement")

    assert store.read_features(season=2024, name="game.bin") == b"canary-replacement"


def test_ac9_existing_leaf_is_an_explicit_create_collision(tmp_path):
    store = DatasetStore(tmp_path / "dataset", AllowReads())
    store.write_labels(season=2024, name="game.bin", payload=b"first")

    with pytest.raises(
        StorageContainmentError,
        match=r"STORAGE_CREATE_COLLISION component=dataset.label",
    ):
        store.write_labels(season=2024, name="game.bin", payload=b"second")


def test_ac10_dataset_hook_can_replace_a_leaf_before_open(tmp_path):
    store = DatasetStore(tmp_path / "dataset", AllowReads())
    store.write_features(season=2024, name="game.bin", payload=b"original")
    leaf = tmp_path / "dataset" / "features" / "2024" / "game.bin"
    replacement = leaf.with_name("replacement.bin")
    replacement.write_bytes(b"replacement")

    def replace_leaf(hook: str) -> None:
        if hook == "after_dataset_season_pin_before_leaf_open":
            replacement.replace(leaf)

    store._hook = replace_leaf

    with pytest.raises(
        StorageContainmentError,
        match=r"STORAGE_ENTRY_CHANGED component=dataset.feature",
    ):
        store.read_features(season=2024, name="game.bin")


@pytest.mark.parametrize(
    ("operation", "kind", "component", "leaf_component"),
    [
        ("read_features", "features", "dataset.root", "dataset.feature"),
        ("read_features", "features", "dataset.features", "dataset.feature"),
        ("read_features", "features", "dataset.season", "dataset.feature"),
        ("read_features", "features", "dataset.feature", "dataset.feature"),
        ("read_labels", "labels", "dataset.root", "dataset.label"),
        ("read_labels", "labels", "dataset.labels", "dataset.label"),
        ("read_labels", "labels", "dataset.season", "dataset.label"),
        ("read_labels", "labels", "dataset.label", "dataset.label"),
        ("read_manifest", "manifests", "dataset.root", "dataset.manifest"),
        ("read_manifest", "manifests", "dataset.manifests", "dataset.manifest"),
        ("read_manifest", "manifests", "dataset.season", "dataset.manifest"),
        ("read_manifest", "manifests", "dataset.manifest", "dataset.manifest"),
        ("make_manifest", "features", "dataset.root", "dataset.feature"),
        ("make_manifest", "features", "dataset.features", "dataset.feature"),
        ("make_manifest", "features", "dataset.season", "dataset.feature"),
        ("make_manifest", "features", "dataset.feature", "dataset.feature"),
        ("write_features", "features", "dataset.root", ""),
        ("write_features", "features", "dataset.features", ""),
        ("write_features", "features", "dataset.season", ""),
        ("write_labels", "labels", "dataset.root", ""),
        ("write_labels", "labels", "dataset.labels", ""),
        ("write_labels", "labels", "dataset.season", ""),
        ("write_manifest", "manifests", "dataset.root", ""),
        ("write_manifest", "manifests", "dataset.manifests", ""),
        ("write_manifest", "manifests", "dataset.season", ""),
    ],
)
@pytest.mark.parametrize("replacement", ["inode", "symlink"])
def test_dataset_component_replacement_matrix_for_every_operation(
    tmp_path, operation, kind, component, leaf_component, replacement
):
    root = tmp_path / "dataset"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "canary").write_bytes(b"outside-canary")
    store = DatasetStore(root, AllowReads())
    store.write_features(season=2024, name="features.bin", payload=b"features")
    store.write_labels(season=2024, name="labels.bin", payload=b"labels")
    manifest = store.make_manifest(
        season=2024,
        schema={"columns": ["x"]},
        population={"games": []},
        features={"name": "features.bin"},
        labels={"name": "labels.bin"},
        observation_ids=("observation-1",),
        game_type_hash="a" * 64,
    )
    manifest_path = store.write_manifest(manifest)
    replacement_manifest = store.make_manifest(
        season=2024,
        schema={"columns": ["replacement"]},
        population={"games": []},
        features={"name": "features.bin"},
        labels={"name": "labels.bin"},
        observation_ids=("observation-replacement",),
        game_type_hash="c" * 64,
    )
    names = {
        "features": "features.bin",
        "labels": "labels.bin",
        "manifests": manifest_path.name,
    }
    target = {
        "dataset.root": root,
        f"dataset.{kind}": root / kind,
        "dataset.season": root / kind / "2024",
        leaf_component: root / kind / "2024" / names[kind],
    }[component]
    hook = (
        "after_dataset_season_pin_before_leaf_open"
        if component == leaf_component
        else (
            "before_dataset_leaf_publish"
            if operation.startswith("write_")
            else "after_dataset_leaf_pin_before_read_or_hash"
        )
    )

    def replace_component(observed_hook: str) -> None:
        if observed_hook != hook:
            return
        retired = target.with_name(f"{target.name}.retired")
        target.rename(retired)
        if replacement == "inode":
            if component == leaf_component:
                target.write_bytes(b"replacement-canary")
            else:
                target.mkdir()
                (target / "canary").write_bytes(b"replacement-canary")
        else:
            target.symlink_to(outside, target_is_directory=component != leaf_component)

    store._hook = replace_component
    expected_code = (
        "STORAGE_ENTRY_CHANGED"
        if component == leaf_component and replacement == "inode"
        else "STORAGE_ENTRY_TYPE_INVALID"
        if component == leaf_component
        else "STORAGE_FINAL_DRIFT"
    )
    expected_component = leaf_component if component == leaf_component else component

    with pytest.raises(
        StorageContainmentError,
        match=rf"{expected_code} component={expected_component}",
    ):
        if operation == "read_features":
            store.read_features(season=2024, name="features.bin")
        elif operation == "read_labels":
            store.read_labels(season=2024, name="labels.bin")
        elif operation == "read_manifest":
            store.read_manifest(season=2024, name=manifest_path.name)
        elif operation == "make_manifest":
            store.make_manifest(
                season=2024,
                schema={"columns": ["x"]},
                population={"games": []},
                features={"name": "features.bin"},
                labels=None,
                observation_ids=("observation-2",),
                game_type_hash="b" * 64,
            )
        elif operation == "write_features":
            store.write_features(season=2024, name="new.bin", payload=b"features-canary")
        elif operation == "write_labels":
            store.write_labels(season=2024, name="new.bin", payload=b"labels-canary")
        else:
            store.write_manifest(replacement_manifest)

    if replacement == "inode":
        canary = target if component == leaf_component else target / "canary"
        assert canary.read_bytes() == b"replacement-canary"
    else:
        assert target.is_symlink()
        assert (target / "canary").read_bytes() == b"outside-canary"


def test_dataset_resources_balance_and_followup_succeeds(tmp_path, monkeypatch):
    store = DatasetStore(tmp_path / "dataset", AllowReads())
    store.write_features(season=2024, name="features.bin", payload=b"features")
    open_descriptors: set[int] = set()
    original_open = dataset_module.os.open
    original_close = dataset_module.os.close

    def track_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        open_descriptors.add(descriptor)
        return descriptor

    def track_close(descriptor):
        try:
            return original_close(descriptor)
        finally:
            open_descriptors.discard(descriptor)

    monkeypatch.setattr(dataset_module.os, "open", track_open)
    monkeypatch.setattr(dataset_module.os, "close", track_close)
    monkeypatch.setattr(
        dataset_module.os,
        "supports_dir_fd",
        (*dataset_module.os.supports_dir_fd, track_open),
    )

    assert store.read_features(season=2024, name="features.bin") == b"features"
    assert open_descriptors == set()

    def fail_read(hook: str) -> None:
        if hook == "after_dataset_leaf_pin_before_read_or_hash":
            raise RuntimeError("read canary")

    store._hook = fail_read
    with pytest.raises(RuntimeError, match="read canary"):
        store.read_features(season=2024, name="features.bin")
    assert open_descriptors == set()

    def fail_write(hook: str) -> None:
        if hook == "before_dataset_leaf_publish":
            raise RuntimeError("write canary")

    store._hook = fail_write
    with pytest.raises(RuntimeError, match="write canary"):
        store.write_features(season=2024, name="failed.bin", payload=b"failed")
    assert open_descriptors == set()

    store._hook = None
    store.write_features(season=2024, name="followup.bin", payload=b"followup")
    assert store.read_features(season=2024, name="followup.bin") == b"followup"
    assert open_descriptors == set()


@pytest.mark.parametrize("replacement_point", ["temporary", "final"])
def test_dataset_publish_replacement_cannot_succeed(tmp_path, monkeypatch, replacement_point):
    root = tmp_path / "dataset"
    store = DatasetStore(root, AllowReads())
    season = root / "features" / "2024"
    final = season / "game.bin"
    original_link = dataset_module.os.link

    def replace_during_publish(
        source,
        destination,
        *,
        src_dir_fd=None,
        dst_dir_fd=None,
        follow_symlinks=True,
    ):
        source_path = season / source
        if replacement_point == "temporary":
            dataset_module.os.unlink(source, dir_fd=src_dir_fd)
            source_path.write_bytes(b"temporary-canary")
            return original_link(
                source,
                destination,
                src_dir_fd=src_dir_fd,
                dst_dir_fd=dst_dir_fd,
                follow_symlinks=follow_symlinks,
            )
        result = original_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        final.unlink()
        final.write_bytes(b"final-canary")
        return result

    monkeypatch.setattr(dataset_module.os, "link", replace_during_publish)
    monkeypatch.setattr(
        dataset_module.os,
        "supports_dir_fd",
        (*dataset_module.os.supports_dir_fd, replace_during_publish),
    )
    monkeypatch.setattr(
        dataset_module.os,
        "supports_follow_symlinks",
        (*dataset_module.os.supports_follow_symlinks, replace_during_publish),
    )

    with pytest.raises(
        StorageContainmentError,
        match=r"STORAGE_ENTRY_CHANGED component=dataset.feature",
    ):
        store.write_features(season=2024, name="game.bin", payload=b"expected")

    assert not final.exists()


def test_dataset_temp_replacement_before_link_leaves_no_canonical_artifact(tmp_path):
    root = tmp_path / "dataset"
    store = DatasetStore(root, AllowReads())
    season = root / "features" / "2024"
    final = season / "game.bin"

    def replace_temporary_before_link(hook: str) -> None:
        if hook != "before_dataset_leaf_publish":
            return
        temporary = next(season.glob(".game.bin.*.tmp"))
        temporary.unlink()
        temporary.write_bytes(b"attacker-bytes")

    store._hook = replace_temporary_before_link
    with pytest.raises(
        StorageContainmentError,
        match=r"STORAGE_ENTRY_CHANGED component=dataset.feature",
    ):
        store.write_features(season=2024, name="game.bin", payload=b"expected")

    assert not final.exists()


def population_snapshot() -> PopulationSnapshot:
    game = PopulationGame(
        game_pk=123,
        official_start_utc=datetime(2025, 4, 1, 17, tzinfo=UTC),
        game_type="R",
        status=GameStatus.PREVIEW,
        away_team="Away",
        home_team="Home",
        game_date=date(2025, 4, 1),
    )
    return PopulationSnapshot(
        snapshot_id="population-snapshot-1",
        zone="America/New_York",
        local_date=date(2025, 4, 1),
        observed_at=datetime(2025, 4, 1, 12, tzinfo=UTC),
        expected_game_pks=(123,),
        games=(game,),
        observation_ids=("population-observation-1",),
    )


def test_feature_and_label_bytes_use_physically_separate_namespaces(tmp_path):
    authorizer = AllowReads()
    store = DatasetStore(tmp_path / "dataset", authorizer)

    feature_path = store.write_features(season=2024, name="game-123.bin", payload=b"feature-bytes")
    label_path = store.write_labels(season=2024, name="game-123.bin", payload=b"label-bytes")

    assert feature_path != label_path
    assert feature_path.parts[-3:] == ("features", "2024", "game-123.bin")
    assert label_path.parts[-3:] == ("labels", "2024", "game-123.bin")
    assert store.read_features(season=2024, name="game-123.bin") == b"feature-bytes"
    assert store.read_labels(season=2024, name="game-123.bin") == b"label-bytes"
    assert authorizer.calls == [
        (2024, "dataset.features", "features/2024/game-123.bin"),
        (2024, "dataset.labels", "labels/2024/game-123.bin"),
    ]


def test_manifest_binds_committed_bytes_and_dataset_paths_are_contained(tmp_path):
    store = DatasetStore(tmp_path / "dataset", AllowReads())
    store.write_features(season=2024, name="features.bin", payload=b"original")
    manifest = store.make_manifest(
        season=2024,
        schema={"columns": ["x"]},
        population={"games": []},
        features={"name": "features.bin"},
        labels=None,
        observation_ids=("observation-1",),
        game_type_hash="a" * 64,
    )
    (tmp_path / "dataset" / manifest.feature_uri).write_bytes(b"changed")

    with pytest.raises(ValueError, match="digest does not match"):
        store.write_manifest(manifest)
    with pytest.raises(ValueError, match="single filename"):
        store.write_features(season=2024, name="../escape.bin", payload=b"x")


@pytest.mark.parametrize(
    ("kind", "component"),
    [("features", "dataset.feature"), ("labels", "dataset.label")],
)
def test_manifest_rejects_artifact_replacement_after_hash_before_publication(
    tmp_path, kind, component
):
    root = tmp_path / "dataset"
    store = DatasetStore(root, AllowReads())
    store.write_features(season=2024, name="features.bin", payload=b"feature-bytes")
    store.write_labels(season=2024, name="labels.bin", payload=b"label-bytes")
    manifest = store.make_manifest(
        season=2024,
        schema={"columns": ["x"]},
        population={"games": []},
        features={"name": "features.bin"},
        labels={"name": "labels.bin"},
        observation_ids=("observation-1",),
        game_type_hash="a" * 64,
    )
    manifest_path = root / "manifests" / "2024" / f"{manifest.version}.json"
    replacement = root / kind / "2024" / "replacement.bin"
    replacement.write_bytes(b"attacker-bytes")

    def replace_feature_after_hash(hook: str) -> None:
        if hook == "after_dataset_manifest_artifact_verify_before_manifest_publish":
            replacement.replace(root / kind / "2024" / f"{kind}.bin")

    store._hook = replace_feature_after_hash
    with pytest.raises(
        StorageContainmentError,
        match=rf"STORAGE_ENTRY_CHANGED component={component}",
    ):
        store.write_manifest(manifest)

    assert not manifest_path.exists()


def test_dataset_rejects_platform_paths_and_symlinked_namespaces(tmp_path):
    store = DatasetStore(tmp_path / "dataset", AllowReads())

    with pytest.raises(ValueError, match="single filename"):
        store.write_features(season=2024, name=r"C:\escape.bin", payload=b"x")

    outside = tmp_path / "outside"
    outside.mkdir()
    features = tmp_path / "dataset" / "features"
    features.mkdir(parents=True)
    (features / "2024").symlink_to(outside, target_is_directory=True)

    with pytest.raises(
        StorageContainmentError,
        match=r"STORAGE_ENTRY_TYPE_INVALID component=dataset.season",
    ):
        store.write_features(season=2024, name="escape.bin", payload=b"x")


def test_manifest_identity_binds_season_and_game_type_digest_but_not_uri(tmp_path):
    store = DatasetStore(tmp_path / "dataset", AllowReads())
    for season in (2024, 2025):
        store.write_features(season=season, name="features.bin", payload=b"same")
    digest = "b" * 64
    common = {
        "schema": {"columns": ["x"]},
        "population": {"games": []},
        "features": {"name": "features.bin"},
        "labels": None,
        "observation_ids": ("observation-1",),
        "game_type_hash": digest,
    }
    manifest_2024 = store.make_manifest(season=2024, **common)
    manifest_2025 = store.make_manifest(season=2025, **common)

    assert manifest_2024.version != manifest_2025.version
    assert (
        manifest_2024.version
        == type(manifest_2024)(
            season=manifest_2024.season,
            schema_hash=manifest_2024.schema_hash,
            population_hash=manifest_2024.population_hash,
            feature_hash=manifest_2024.feature_hash,
            label_hash=manifest_2024.label_hash,
            observation_ids=manifest_2024.observation_ids,
            game_type_hash=manifest_2024.game_type_hash,
            version=manifest_2024.version,
            feature_uri="alternate/location.bin",
        ).version
    )
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        store.make_manifest(season=2024, **{**common, "game_type_hash": "not-a-digest"})


def test_feature_snapshot_requires_strict_cutoff_and_rejects_population_lineage():
    cutoff = datetime(2025, 4, 1, 17, tzinfo=UTC)
    snapshot = FeatureSnapshot(
        values=(1.0,),
        order=("team_win_pct",),
        feature_observation_ids=("feature-observation-1",),
        max_available_at=cutoff,
    )

    with pytest.raises(TimestampError, match="before official_start_utc"):
        snapshot.require_before(cutoff)
    with pytest.raises(TimestampError, match="before official_start_utc"):
        snapshot.require_before(cutoff - timedelta(seconds=1))
    with pytest.raises(PopulationFeatureBoundaryError, match="cannot enter feature lineage"):
        snapshot.reject_population_lineage(population_snapshot().snapshot_id)

    snapshot.reject_population_lineage(None)
