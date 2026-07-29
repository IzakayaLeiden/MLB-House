import json
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mlb_predictor.config import ApiConfig, PredictorConfig, RetryConfig
from mlb_predictor.errors import (
    ArtifactError,
    ModelUnavailableError,
    PredictionUnavailableError,
)
from mlb_predictor.mlb.client import FetchResult, MlbClientError
from mlb_predictor.modeling.artifact import canonical_hash, read_json, write_new_json
from mlb_predictor.modeling.candidates import TEAM_FEATURES
from mlb_predictor.modeling.runtime import PromotedBundle, model_document
from mlb_predictor.prediction.adapters import RuntimePredictionAdapter, build_runtime_adapter

_START = datetime(2026, 7, 24, 23, tzinfo=UTC)
_HASH = "a" * 64


class FakeClient:
    def __init__(
        self,
        *,
        feed_type: Any = "R",
        feed_state: str = "Preview",
        feed_start: datetime = _START,
        game_pk: Any = 700,
        home_team_id: Any = 1,
        away_team_id: Any = 2,
        season: Any = "2026",
        fetched_at: datetime | None = None,
    ) -> None:
        self.feed_type = feed_type
        self.feed_state = feed_state
        self.feed_start = feed_start
        self.game_pk = game_pk
        self.home_team_id = home_team_id
        self.away_team_id = away_team_id
        self.season = season
        self.fetched_at = fetched_at or _START - timedelta(minutes=10)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def fetch(self, endpoint: str, params: dict[str, Any]) -> FetchResult:
        self.calls.append((endpoint, dict(params)))
        if endpoint == "game_feed":
            payload = {
                "gameData": {
                    "game": {"pk": self.game_pk, "type": self.feed_type, "season": self.season},
                    "teams": {
                        "away": {"id": self.away_team_id},
                        "home": {"id": self.home_team_id},
                    },
                    "status": {"abstractGameState": self.feed_state},
                    "datetime": {"dateTime": self.feed_start.isoformat()},
                }
            }
        elif endpoint == "schedule":
            payload = {"dates": [{"games": [_final_game()]}]}
        else:
            raise AssertionError(f"unexpected endpoint: {endpoint}")
        return FetchResult(
            endpoint=endpoint,
            params={str(key): str(value) for key, value in params.items()},
            request_hash=f"{endpoint}-request",
            status=200,
            headers={},
            fetched_at=self.fetched_at,
            body=b"{}",
            payload=payload,
        )


def _final_game() -> dict[str, object]:
    return {
        "gamePk": 600,
        "gameDate": "2026-07-23T20:00:00Z",
        "season": "2026",
        "gameType": "R",
        "status": {
            "abstractGameState": "Final",
            "detailedState": "Final",
            "codedGameState": "F",
            "completedAt": "2026-07-23T23:00:00Z",
        },
        "teams": {
            "away": {"team": {"id": 2, "name": "Away"}},
            "home": {"team": {"id": 3, "name": "Prior Home"}},
        },
        "linescore": {"teams": {"away": {"runs": 2}, "home": {"runs": 1}}},
    }


def _adapter(tmp_path, client: FakeClient) -> RuntimePredictionAdapter:
    promoted = tmp_path / "promoted"
    document = model_document(
        feature_names=TEAM_FEATURES,
        imputation_values=(0.0,) * len(TEAM_FEATURES),
        scaler_mean=(0.0,) * len(TEAM_FEATURES),
        scaler_scale=(1.0,) * len(TEAM_FEATURES),
        coefficients=(0.0,) * len(TEAM_FEATURES),
        intercept=0.0,
        training_contract_sha256=_HASH,
    )
    write_new_json(promoted / "model.json", document)
    bundle = PromotedBundle.build(
        document,
        source_commit="b" * 40,
        package_version="0.1.0",
        config_sha256=_HASH,
        feature_schema_sha256=_HASH,
        candidate_policy_sha256=_HASH,
        dataset_receipt_sha256=_HASH,
        candidate_lock_receipt_sha256=_HASH,
        selection_receipt_sha256=_HASH,
        holdout_open_receipt_sha256=_HASH,
        evaluation_receipt_sha256=_HASH,
        parity_receipt_sha256=_HASH,
    )
    write_new_json(promoted / "manifest.json", bundle.manifest)
    return RuntimePredictionAdapter(
        PredictorConfig(),
        bundle_root=promoted,
        state_root=tmp_path / "state",
        client=client,
    )


@pytest.mark.parametrize("game_type", ("R", "F", "D", "L", "W"))
def test_runtime_adapter_builds_team_snapshot_for_all_promoted_game_types(
    tmp_path, game_type: str
) -> None:
    client = FakeClient(feed_type=game_type)
    adapter = _adapter(tmp_path, client)

    snapshot = adapter.acquire_feature(700, _START)

    assert snapshot.order == TEAM_FEATURES
    assert len(snapshot.feature_observation_ids) == 2
    assert snapshot.max_available_at < _START
    assert snapshot.values[0] == pytest.approx(0.5)
    assert snapshot.values[1] == pytest.approx(1.0)
    assert snapshot.values[6] == pytest.approx(0.5)
    assert snapshot.values[7] == pytest.approx(1.0)
    observations = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "state" / "live-observations" / "observation-index").glob("*.json")
    ]
    assert set(snapshot.feature_observation_ids) == {
        observation["observation_id"] for observation in observations
    }
    assert {observation["endpoint"] for observation in observations} == {"game_feed", "schedule"}
    assert (
        next(params for endpoint, params in client.calls if endpoint == "schedule")["startDate"]
        == "2025-01-01"
    )


def test_runtime_adapter_translates_population_client_failure(tmp_path) -> None:
    class FailingClient(FakeClient):
        def fetch(self, endpoint: str, params: dict[str, Any]) -> FetchResult:
            raise MlbClientError("transport failed")

    adapter = _adapter(tmp_path, FailingClient())

    with pytest.raises(ArtifactError, match="population schedule acquisition failed"):
        tuple(adapter.population(_START, _START + timedelta(days=1), ZoneInfo("UTC")))


@pytest.mark.parametrize(
    ("failed_endpoint", "message"),
    [
        ("game_feed", "target game feed is unavailable"),
        ("schedule", "historical schedule is unavailable"),
    ],
)
def test_runtime_adapter_translates_feature_client_failures(
    tmp_path, failed_endpoint: str, message: str
) -> None:
    class FailingClient(FakeClient):
        def fetch(self, endpoint: str, params: dict[str, Any]) -> FetchResult:
            if endpoint == failed_endpoint:
                raise MlbClientError("transport failed")
            return super().fetch(endpoint, params)

    adapter = _adapter(tmp_path, FailingClient())

    with pytest.raises(PredictionUnavailableError, match=message):
        adapter.acquire_feature(700, _START)


def test_runtime_adapter_excludes_legitimate_nonfinal_history(tmp_path) -> None:
    class MixedHistoryClient(FakeClient):
        def fetch(self, endpoint: str, params: dict[str, Any]) -> FetchResult:
            result = super().fetch(endpoint, params)
            if endpoint != "schedule":
                return result
            cancelled = {
                **_final_game(),
                "gamePk": 601,
                "status": {
                    "abstractGameState": "Final",
                    "detailedState": "Cancelled",
                    "codedGameState": "D",
                },
            }
            return FetchResult(
                endpoint=result.endpoint,
                params=result.params,
                request_hash=result.request_hash,
                status=result.status,
                headers=result.headers,
                fetched_at=result.fetched_at,
                body=result.body,
                payload={"dates": [{"games": [_final_game(), cancelled]}]},
            )

    snapshot = _adapter(tmp_path, MixedHistoryClient()).acquire_feature(700, _START)

    assert snapshot.order == TEAM_FEATURES
    assert len(snapshot.feature_observation_ids) == 2


def test_runtime_adapter_replays_matching_cached_snapshot_without_network(tmp_path) -> None:
    client = FakeClient()
    adapter = _adapter(tmp_path, client)
    created = adapter.acquire_feature(700, _START)
    calls_before_replay = len(client.calls)

    cached = adapter.cached_feature(700, adapter.model_version(), _START)

    assert cached == created
    assert len(client.calls) == calls_before_replay
    assert adapter.cached_feature(700, "different-model", _START) is None


def test_runtime_adapter_rejects_cutoff_evidence(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient(fetched_at=_START))

    with pytest.raises(PredictionUnavailableError, match="at or after start"):
        adapter.acquire_feature(700, _START)


def test_runtime_adapter_rejects_excluded_target_type(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient(feed_type="S"))

    with pytest.raises(PredictionUnavailableError, match="not eligible"):
        adapter.acquire_feature(700, _START)


def test_runtime_adapter_rejects_feed_start_mismatch_and_live_feed(tmp_path) -> None:
    mismatch = _adapter(tmp_path / "mismatch", FakeClient(feed_start=_START + timedelta(hours=1)))
    with pytest.raises(PredictionUnavailableError, match="does not match population"):
        mismatch.acquire_feature(700, _START)

    live = _adapter(tmp_path / "live", FakeClient(feed_state="Live"))
    with pytest.raises(PredictionUnavailableError, match="pregame"):
        live.acquire_feature(700, _START)


def test_runtime_adapter_rejects_rescheduled_or_misbound_cached_snapshot(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient())
    adapter.acquire_feature(700, _START)
    path = adapter._snapshot_path(700, adapter.model_version())

    with pytest.raises(ArtifactError, match="identity mismatch"):
        adapter.cached_feature(700, adapter.model_version(), _START + timedelta(hours=1))

    document = read_json(path)
    document["game_pk"] = 701
    body = {key: value for key, value in document.items() if key != "sha256"}
    document["sha256"] = canonical_hash(body)
    path.unlink()
    write_new_json(path, document)
    with pytest.raises(ArtifactError, match="identity mismatch"):
        adapter.cached_feature(700, adapter.model_version(), _START)


@pytest.mark.parametrize("value", (True, "700", 700.0, 0, -1))
def test_runtime_adapter_rejects_non_json_integer_cached_game_pk(tmp_path, value: object) -> None:
    adapter = _adapter(tmp_path, FakeClient())
    adapter.acquire_feature(700, _START)
    path = adapter._snapshot_path(700, adapter.model_version())
    document = read_json(path)
    document["game_pk"] = value
    body = {key: item for key, item in document.items() if key != "sha256"}
    document["sha256"] = canonical_hash(body)
    path.unlink()
    write_new_json(path, document)

    with pytest.raises(ArtifactError, match="identity mismatch"):
        adapter.cached_feature(700, adapter.model_version(), _START)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("feature_observation_ids", "observation"),
        ("feature_observation_ids", []),
        ("feature_observation_ids", [1]),
        ("missing_codes", "missing"),
        ("missing_codes", [1]),
        ("imputation_sources", [["key", "value"]]),
        ("imputation_sources", {"key": 1}),
    ],
)
def test_runtime_adapter_rejects_malformed_cached_evidence_fields(
    tmp_path, field: str, value: object
) -> None:
    adapter = _adapter(tmp_path, FakeClient())
    adapter.acquire_feature(700, _START)
    path = adapter._snapshot_path(700, adapter.model_version())
    document = read_json(path)
    document[field] = value
    body = {key: item for key, item in document.items() if key != "sha256"}
    document["sha256"] = canonical_hash(body)
    path.unlink()
    write_new_json(path, document)

    with pytest.raises(ArtifactError, match="evidence fields"):
        adapter.cached_feature(700, adapter.model_version(), _START)


def test_runtime_adapter_rejects_oversized_cached_feature_value(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient())
    adapter.acquire_feature(700, _START)
    path = adapter._snapshot_path(700, adapter.model_version())
    document = read_json(path)
    document["values"][0] = 10**1000
    body = {key: item for key, item in document.items() if key != "sha256"}
    document["sha256"] = canonical_hash(body)
    path.unlink()
    write_new_json(path, document)

    with pytest.raises(ArtifactError, match="invalid"):
        adapter.cached_feature(700, adapter.model_version(), _START)


def test_runtime_adapter_rejects_invalid_present_cache(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient())
    adapter.acquire_feature(700, _START)
    path = adapter._snapshot_path(700, adapter.model_version())
    document = read_json(path)
    document["values"] = ["corrupt"]
    path.unlink()
    write_new_json(path, document)

    with pytest.raises(ArtifactError):
        adapter.cached_feature(700, adapter.model_version(), _START)


def test_runtime_adapter_rejects_cached_evidence_at_current_cutoff(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient())
    adapter.acquire_feature(700, _START)
    path = adapter._snapshot_path(700, adapter.model_version())
    document = read_json(path)
    document["max_available_at"] = _START.isoformat()
    body = {key: value for key, value in document.items() if key != "sha256"}
    document["sha256"] = canonical_hash(body)
    path.unlink()
    write_new_json(path, document)

    with pytest.raises(ArtifactError, match="not before official start"):
        adapter.cached_feature(700, adapter.model_version(), _START)


def test_runtime_adapter_loads_only_explicit_bundle_and_writes_only_state(tmp_path) -> None:
    client = FakeClient()
    workspace_root = tmp_path / "workspace"
    state_root = tmp_path / "state"
    _adapter(workspace_root, client)
    bundle_root = workspace_root / "promoted"
    adapter = RuntimePredictionAdapter(
        PredictorConfig(),
        bundle_root=bundle_root,
        state_root=state_root,
        client=client,
    )

    adapter.acquire_feature(700, _START)

    assert not any(
        path.name in {"prediction-snapshots", "live-observations"}
        for path in bundle_root.rglob("*")
    )
    assert (state_root / "prediction-snapshots").is_dir()
    assert (state_root / "live-observations").is_dir()


@pytest.mark.parametrize("bundle_name", ("missing", "corrupt"))
def test_runtime_adapter_rejects_unready_explicit_bundle_without_network(
    tmp_path, bundle_name: str
) -> None:
    client = FakeClient()
    bundle_root = tmp_path / bundle_name
    if bundle_name == "corrupt":
        bundle_root.mkdir()
        (bundle_root / "model.json").write_text("{", encoding="utf-8")
        (bundle_root / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactError):
        RuntimePredictionAdapter(
            PredictorConfig(),
            bundle_root=bundle_root,
            state_root=tmp_path / "state",
            client=client,
        )

    assert client.calls == []


@pytest.mark.parametrize(
    "mutation", ("missing-feature-bundle", "model-version", "training-contract")
)
def test_runtime_adapter_rejects_near_valid_bundle_binding_mutations(
    tmp_path, mutation: str
) -> None:
    client = FakeClient()
    _adapter(tmp_path, client)
    promoted = tmp_path / "promoted"
    model_path = promoted / "model.json"
    manifest_path = promoted / "manifest.json"
    model = read_json(model_path)
    manifest = read_json(manifest_path)
    if mutation == "missing-feature-bundle":
        del model["feature_bundle"]
        model_path.unlink()
        write_new_json(model_path, model)
    elif mutation == "model-version":
        manifest["model_version"] = "sha256:" + "f" * 64
        manifest_path.unlink()
        write_new_json(manifest_path, manifest)
    else:
        manifest["training_contract_sha256"] = "f" * 64
        manifest_path.unlink()
        write_new_json(manifest_path, manifest)

    with pytest.raises(ArtifactError):
        RuntimePredictionAdapter(
            PredictorConfig(),
            bundle_root=promoted,
            state_root=tmp_path / "state-mutated",
            client=client,
        )
    assert client.calls == []


def test_runtime_adapter_does_not_fall_back_from_missing_explicit_bundle(tmp_path) -> None:
    client = FakeClient()
    valid = _adapter(tmp_path / "valid", client)
    assert valid.model_version().startswith("sha256:")
    client.calls.clear()

    with pytest.raises(ArtifactError):
        RuntimePredictionAdapter(
            PredictorConfig(),
            bundle_root=tmp_path / "missing",
            state_root=tmp_path / "valid",
            client=client,
        )

    assert client.calls == []


def test_runtime_adapter_missing_default_package_bundle_fails_before_network(
    tmp_path, monkeypatch
) -> None:
    def no_network(*args, **kwargs):
        raise AssertionError("network client must not be constructed")

    monkeypatch.setattr("mlb_predictor.prediction.adapters.MlbStatsClient", no_network)
    monkeypatch.setattr(
        "mlb_predictor.prediction.adapters.resources.files",
        lambda package: (_ for _ in ()).throw(ModuleNotFoundError(package)),
    )

    with pytest.raises(ModelUnavailableError, match="no promoted model"):
        build_runtime_adapter(PredictorConfig(), state_root=tmp_path / "state")


def test_runtime_adapter_invalid_state_fails_before_network(tmp_path, monkeypatch) -> None:
    client = FakeClient()
    _adapter(tmp_path / "bundle", client)
    state_root = tmp_path / "invalid-state"
    state_root.write_text("not a directory", encoding="utf-8")

    def no_network(*args, **kwargs):
        raise AssertionError("network client must not be constructed")

    monkeypatch.setattr("mlb_predictor.prediction.adapters.MlbStatsClient", no_network)
    with pytest.raises(ArtifactError, match="state namespace"):
        RuntimePredictionAdapter(
            PredictorConfig(),
            bundle_root=tmp_path / "bundle" / "promoted",
            state_root=state_root,
        )
    assert state_root.read_text(encoding="utf-8") == "not a directory"


def test_runtime_adapter_rejects_overlapping_bundle_and_state_before_network(tmp_path) -> None:
    client = FakeClient()
    _adapter(tmp_path / "bundle", client)
    bundle_root = tmp_path / "bundle" / "promoted"

    with pytest.raises(ArtifactError, match="must not overlap"):
        RuntimePredictionAdapter(
            PredictorConfig(),
            bundle_root=bundle_root,
            state_root=bundle_root / "state",
            client=client,
        )

    assert client.calls == []


def test_runtime_adapter_binds_explicit_retry_policy_from_config(tmp_path) -> None:
    client = FakeClient()
    _adapter(tmp_path / "bundle", client)
    config = PredictorConfig(
        api=ApiConfig(
            base_url="https://example.invalid/api",
            retry=RetryConfig(max_retries=7, timeout_seconds=12.5),
        )
    )
    adapter = RuntimePredictionAdapter(
        config,
        bundle_root=tmp_path / "bundle" / "promoted",
        state_root=tmp_path / "state",
    )

    assert adapter._client._retry_policy.max_retries == 7
    assert adapter._client._timeout == 12.5
    assert adapter._client._base_url == "https://example.invalid/api"


def test_runtime_adapter_requires_explicit_state_root(tmp_path) -> None:
    client = FakeClient()
    _adapter(tmp_path / "bundle", client)

    with pytest.raises(ArtifactError, match="state root is required"):
        RuntimePredictionAdapter(
            PredictorConfig(),
            bundle_root=tmp_path / "bundle" / "promoted",
            client=client,
        )

    assert client.calls == []


@pytest.mark.parametrize("value", (True, "700", 700.0, 0, -1))
def test_runtime_adapter_rejects_non_json_integer_requested_game_pk(
    tmp_path, value: object
) -> None:
    client = FakeClient()
    adapter = _adapter(tmp_path, client)

    with pytest.raises(ValueError, match="positive JSON integer"):
        adapter.acquire_feature(value, _START)

    assert client.calls == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"game_pk": True}, "does not match population"),
        ({"game_pk": "700"}, "does not match population"),
        ({"game_pk": 700.0}, "does not match population"),
        ({"home_team_id": True}, "target teams are invalid"),
        ({"home_team_id": "1"}, "target teams are invalid"),
        ({"home_team_id": 1.0}, "target teams are invalid"),
        ({"away_team_id": False}, "target teams are invalid"),
        ({"away_team_id": "2"}, "target teams are invalid"),
        ({"away_team_id": 2.0}, "target teams are invalid"),
    ],
)
def test_runtime_adapter_rejects_non_json_integer_feed_game_and_team_ids(
    tmp_path, kwargs: dict[str, object], message: str
) -> None:
    adapter = _adapter(tmp_path, FakeClient(**kwargs))

    with pytest.raises(PredictionUnavailableError, match=message):
        adapter.acquire_feature(700, _START)


@pytest.mark.parametrize("feed_type", (None, True, 1, [], {}, "r"))
def test_runtime_adapter_rejects_malformed_feed_game_type(tmp_path, feed_type: object) -> None:
    adapter = _adapter(tmp_path, FakeClient(feed_type=feed_type))

    with pytest.raises(PredictionUnavailableError, match="not eligible"):
        adapter.acquire_feature(700, _START)


@pytest.mark.parametrize("season", (True, 2026, 2026.0, 2026.5, "26", "２０２６", 0, -1))
def test_runtime_adapter_rejects_non_json_integer_feed_season(tmp_path, season: object) -> None:
    client = FakeClient(season=season)
    adapter = _adapter(tmp_path, client)

    with pytest.raises(PredictionUnavailableError, match="target teams are invalid"):
        adapter.acquire_feature(700, _START)

    assert [endpoint for endpoint, _ in client.calls] == ["game_feed"]
