import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from mlb_predictor.config import PredictorConfig
from mlb_predictor.errors import ArtifactError, PredictionUnavailableError
from mlb_predictor.mlb.client import FetchResult
from mlb_predictor.modeling.artifact import canonical_hash, read_json, write_new_json
from mlb_predictor.modeling.candidates import TEAM_FEATURES
from mlb_predictor.modeling.runtime import model_document
from mlb_predictor.prediction.adapters import RuntimePredictionAdapter

_START = datetime(2026, 7, 24, 23, tzinfo=UTC)
_HASH = "a" * 64


class FakeClient:
    def __init__(
        self,
        *,
        feed_type: str = "R",
        feed_state: str = "Preview",
        feed_start: datetime = _START,
        fetched_at: datetime | None = None,
    ) -> None:
        self.feed_type = feed_type
        self.feed_state = feed_state
        self.feed_start = feed_start
        self.fetched_at = fetched_at or _START - timedelta(minutes=10)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def fetch(self, endpoint: str, params: dict[str, Any]) -> FetchResult:
        self.calls.append((endpoint, dict(params)))
        if endpoint == "game_feed":
            payload = {
                "gameData": {
                    "game": {"pk": 700, "type": self.feed_type, "season": "2026"},
                    "teams": {"away": {"id": 2}, "home": {"id": 1}},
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
        feature_order=TEAM_FEATURES,
        imputation=(0.0,) * len(TEAM_FEATURES),
        mean=(0.0,) * len(TEAM_FEATURES),
        scale=(1.0,) * len(TEAM_FEATURES),
        coefficients=(0.0,) * len(TEAM_FEATURES),
        intercept=0.0,
        schema_hash=_HASH,
        package_hash=_HASH,
        refit_rowset_sha256=_HASH,
        game_type_contract_hash=_HASH,
    )
    write_new_json(promoted / "model.json", document)
    manifest = {
        "schema": "mlb_predictor.promoted.v1",
        "model_sha256": document["model_sha256"],
        "model_version": "team-v1",
    }
    write_new_json(promoted / "manifest.json", {**manifest, "sha256": canonical_hash(manifest)})
    return RuntimePredictionAdapter(PredictorConfig(), tmp_path, client=client)


def test_runtime_adapter_builds_team_snapshot_with_only_observation_lineage(tmp_path) -> None:
    adapter = _adapter(tmp_path, FakeClient())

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
        for path in (tmp_path / "live-observations" / "observation-index").glob("*.json")
    ]
    assert set(snapshot.feature_observation_ids) == {
        observation["observation_id"] for observation in observations
    }
    assert {observation["endpoint"] for observation in observations} == {"game_feed", "schedule"}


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
