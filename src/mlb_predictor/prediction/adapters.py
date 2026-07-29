"""Concrete runtime adapters for the live prediction service."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ..config import PredictorConfig
from ..contracts import INCLUDED_GAME_TYPE_SET, FeatureSnapshot
from ..data.historical import ObservationReceipt, parse_historical_schedule
from ..data.store import Observation, ObservationStore
from ..errors import (
    ArtifactError,
    ContractViolationError,
    PredictionUnavailableError,
    TimestampError,
)
from ..features.historical import build_live_team_vector
from ..features.team import TEAM_ROLLING_MISSING_CODE, TEAM_SEASON_MISSING_CODE
from ..mlb.client import FetchResult, MlbStatsClient
from ..modeling.artifact import canonical_hash, read_json, write_new_json
from ..modeling.candidates import TEAM_FEATURES
from ..modeling.runtime import RuntimeModel, load_runtime_model
from .service import PredictionPort


class RuntimePredictionAdapter(PredictionPort):
    """Stats API, immutable snapshot cache, and promoted runtime model boundary."""

    def __init__(
        self,
        config: PredictorConfig,
        artifact_root: str | Path,
        *,
        client: MlbStatsClient | None = None,
    ) -> None:
        self._config = config
        self._root = Path(artifact_root)
        self._client = client or MlbStatsClient(
            timeout=config.api.retry.timeout_seconds, base_url=config.api.base_url
        )
        self._model, self._version = _load_promoted(self._root)
        if self._model.feature_order != TEAM_FEATURES:
            raise ArtifactError("promoted model feature order must be exactly TEAM_FEATURES")
        self._snapshots = self._root / "prediction-snapshots"
        self._observations = ObservationStore(self._root / "live-observations")

    def population(
        self, start: datetime, end: datetime, zone: ZoneInfo
    ) -> Iterable[Mapping[str, Any]]:
        result = self._client.fetch(
            "schedule",
            {
                "startDate": start.date(),
                "endDate": end.date(),
                "sportId": 1,
                "gameType": "R,F,D,L,W",
            },
        )
        # This is deliberately an observation only; it never becomes feature lineage.
        self._observations.append(
            endpoint=result.endpoint,
            params=result.params,
            status=result.status,
            headers=result.headers,
            payload=result.payload,
            fetched_at=result.fetched_at,
        )
        payload = result.payload
        if not isinstance(payload, Mapping) or not isinstance(payload.get("dates"), list):
            raise ArtifactError("schedule response has invalid dates")
        games: list[Mapping[str, Any]] = []
        for day in payload["dates"]:
            if not isinstance(day, Mapping) or not isinstance(day.get("games"), list):
                raise ArtifactError("schedule response has invalid dates")
            for game in day["games"]:
                if not isinstance(game, Mapping):
                    raise ArtifactError("schedule response has invalid game")
                games.append(game)
        return tuple(games)

    def cached_feature(
        self, game_pk: int, model_version: str, official_start: datetime
    ) -> FeatureSnapshot | None:
        if model_version != self._version:
            return None
        if official_start.tzinfo is None or official_start.utcoffset() is None:
            raise ArtifactError("official start must be timezone-aware")
        path = self._snapshot_path(game_pk, model_version)
        if not path.exists():
            return None
        try:
            snapshot = _snapshot_from_document(
                read_json(path),
                game_pk=game_pk,
                official_start_utc=official_start.astimezone(UTC),
                model_version=model_version,
            )
            if snapshot.order != TEAM_FEATURES or snapshot.order != self._model.feature_order:
                raise ArtifactError("cached feature order does not match promoted TEAM model")
            snapshot.require_before(official_start.astimezone(UTC))
        except TimestampError as error:
            raise ArtifactError("cached feature evidence is not before official start") from error
        return snapshot

    def acquire_feature(self, game_pk: int, official_start: datetime) -> FeatureSnapshot:
        if official_start.tzinfo is None:
            raise PredictionUnavailableError("official start must be timezone-aware")
        start_utc = official_start.astimezone(UTC)
        path = self._snapshot_path(game_pk, self._version)
        if path.exists():
            snapshot = self.cached_feature(game_pk, self._version, start_utc)
            if snapshot is None:
                raise ArtifactError("cached feature is missing")
            return snapshot

        feed_result = self._client.fetch("game_feed", {"gamePk": game_pk})
        target = _target_game(feed_result.payload, game_pk, start_utc)
        feed_observation = self._record_pregame_observation(feed_result, start_utc)

        history_result = self._client.fetch(
            "schedule",
            {
                "sportId": "1",
                "startDate": date(target["season"], 1, 1).isoformat(),
                "endDate": (start_utc.date() - timedelta(days=1)).isoformat(),
                "gameType": "R,F,D,L,W",
                "hydrate": "linescore",
            },
        )
        history_observation = self._record_pregame_observation(history_result, start_utc)
        history_receipt: ObservationReceipt = history_observation
        _reject_unfinalized_history(history_result.payload)
        try:
            prior_finals = parse_historical_schedule(
                history_result.payload,
                observation=history_receipt,
                request_hash=history_result.request_hash,
            )
            if any(game.official_start_utc >= start_utc for game in prior_finals):
                raise ValueError("historical schedule contains a non-prior final")
            values = build_live_team_vector(
                game_pk=game_pk,
                official_start_utc=start_utc,
                season=target["season"],
                game_type=target["game_type"],
                home_team_id=target["home_team_id"],
                away_team_id=target["away_team_id"],
                prior_finals=prior_finals,
            )
        except (TypeError, ValueError) as error:
            raise PredictionUnavailableError("strict TEAM feature evidence is invalid") from error

        snapshot = FeatureSnapshot(
            values=values,
            order=TEAM_FEATURES,
            feature_observation_ids=(
                feed_observation.observation_id,
                history_observation.observation_id,
            ),
            max_available_at=max(feed_observation.fetched_at, history_observation.fetched_at),
            missing_codes=_team_missing_codes(values),
        )
        snapshot.require_before(start_utc)
        write_new_json(
            path,
            _snapshot_document(
                snapshot,
                game_pk=game_pk,
                official_start_utc=start_utc,
                model_version=self._version,
            ),
        )
        return snapshot

    def predict(self, feature_snapshot: FeatureSnapshot) -> float:
        if not isinstance(feature_snapshot, FeatureSnapshot):
            raise ArtifactError("runtime requires a FeatureSnapshot")
        if feature_snapshot.order != self._model.feature_order:
            raise ArtifactError("feature snapshot order does not match promoted model")
        return self._model.predict_home_probability(feature_snapshot.values)

    def model_version(self) -> str:
        return self._version

    def _snapshot_path(self, game_pk: int, version: str) -> Path:
        digest = sha256(version.encode("ascii")).hexdigest()
        return self._snapshots / digest / f"{game_pk}.json"

    def _record_pregame_observation(
        self, result: FetchResult, official_start_utc: datetime
    ) -> Observation:
        if result.fetched_at >= official_start_utc:
            raise PredictionUnavailableError("fresh feature evidence was fetched at or after start")
        return self._observations.append(
            endpoint=result.endpoint,
            params=result.params,
            status=result.status,
            headers=result.headers,
            payload=result.payload,
            fetched_at=result.fetched_at,
        )


def _target_game(
    payload: Mapping[str, Any], game_pk: int, official_start_utc: datetime
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise PredictionUnavailableError("game feed is missing gameData")
    game_data = payload.get("gameData")
    if not isinstance(game_data, Mapping):
        raise PredictionUnavailableError("game feed is missing gameData")
    game = game_data.get("game")
    teams = game_data.get("teams")
    status = game_data.get("status")
    datetime_data = game_data.get("datetime")
    if (
        not isinstance(game, Mapping)
        or not isinstance(teams, Mapping)
        or not isinstance(status, Mapping)
        or not isinstance(datetime_data, Mapping)
    ):
        raise PredictionUnavailableError("game feed target metadata is invalid")
    try:
        if _positive_int(game.get("pk"), "target gamePk") != game_pk:
            raise ValueError("game feed does not match requested game")
        feed_start = _parse_feed_start(datetime_data.get("dateTime"))
        if feed_start != official_start_utc:
            raise ValueError("game feed start does not match population start")
    except (TypeError, ValueError) as error:
        raise PredictionUnavailableError(
            "game feed target metadata does not match population"
        ) from error
    game_type = game.get("type")
    if game_type not in INCLUDED_GAME_TYPE_SET:
        raise PredictionUnavailableError("target game type is not eligible")
    if status.get("abstractGameState") != "Preview":
        raise PredictionUnavailableError("target game is not in pregame state")
    try:
        season = _positive_int(game.get("season"), "target season")
        home_team_id = _team_id(teams.get("home"), "home")
        away_team_id = _team_id(teams.get("away"), "away")
    except (TypeError, ValueError) as error:
        raise PredictionUnavailableError("game feed target teams are invalid") from error
    if home_team_id == away_team_id:
        raise PredictionUnavailableError("game feed target teams must differ")
    return {
        "game_type": game_type,
        "season": season,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
    }


def _parse_feed_start(value: Any) -> datetime:
    if not isinstance(value, str):
        raise TypeError("game feed start is invalid")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("game feed start is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("game feed start is invalid")
    return parsed.astimezone(UTC)


def _reject_unfinalized_history(payload: Mapping[str, Any]) -> None:
    dates = payload.get("dates")
    if not isinstance(dates, list):
        return
    for day in dates:
        if not isinstance(day, Mapping):
            continue
        games = day.get("games")
        if not isinstance(games, list):
            continue
        for game in games:
            if not isinstance(game, Mapping) or game.get("gameType") not in INCLUDED_GAME_TYPE_SET:
                continue
            status = game.get("status")
            if (
                not isinstance(status, Mapping)
                or status.get("abstractGameState") != "Final"
                or status.get("detailedState") != "Final"
                or status.get("codedGameState") != "F"
            ):
                raise PredictionUnavailableError(
                    "eligible historical schedule contains an unfinalized game"
                )


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _team_id(value: Any, side: str) -> int:
    if not isinstance(value, Mapping):
        raise TypeError(f"{side} team is missing")
    return _positive_int(value.get("id"), f"{side} team id")


def _team_missing_codes(values: tuple[float, ...]) -> tuple[str, ...]:
    codes: list[str] = []
    if values[1] == 1.0 or values[3] == 1.0:
        codes.append(TEAM_ROLLING_MISSING_CODE)
    if values[5] == 1.0:
        codes.append(TEAM_SEASON_MISSING_CODE)
    if values[7] == 1.0 or values[9] == 1.0:
        codes.append(f"AWAY_{TEAM_ROLLING_MISSING_CODE}")
    if values[11] == 1.0:
        codes.append(f"AWAY_{TEAM_SEASON_MISSING_CODE}")
    return tuple(codes)


def build_runtime_adapter(
    config: PredictorConfig, artifact_root: str | Path
) -> RuntimePredictionAdapter:
    return RuntimePredictionAdapter(config, artifact_root)


def _load_promoted(root: Path) -> tuple[RuntimeModel, str]:
    manifest_path = root / "promoted" / "manifest.json"
    model_path = root / "promoted" / "model.json"
    if not manifest_path.exists() or not model_path.exists():
        raise ArtifactError("no promoted model is installed")
    manifest = read_json(manifest_path)
    required = {"model_sha256", "model_version", "schema", "sha256"}
    if set(manifest) != required or manifest["schema"] != "mlb_predictor.promoted.v1":
        raise ArtifactError("promoted manifest schema mismatch")
    body = {key: manifest[key] for key in required - {"sha256"}}
    if not isinstance(manifest["sha256"], str) or canonical_hash(body) != manifest["sha256"]:
        raise ArtifactError("promoted manifest hash mismatch")
    model = load_runtime_model(model_path)
    document = read_json(model_path)
    if manifest["model_sha256"] != document.get("model_sha256"):
        raise ArtifactError("promoted manifest model hash mismatch")
    if not isinstance(manifest["model_version"], str) or not manifest["model_version"]:
        raise ArtifactError("promoted model version is invalid")
    return model, manifest["model_version"]


def _snapshot_document(
    snapshot: FeatureSnapshot,
    *,
    game_pk: int,
    official_start_utc: datetime,
    model_version: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "feature_observation_ids": list(snapshot.feature_observation_ids),
        "feature_schema": "mlb_predictor.team_features.v1",
        "game_pk": game_pk,
        "imputation_sources": dict(snapshot.imputation_sources),
        "max_available_at": snapshot.max_available_at.isoformat(),
        "missing_codes": list(snapshot.missing_codes),
        "model_version": model_version,
        "official_start_utc": official_start_utc.astimezone(UTC).isoformat(),
        "order": list(snapshot.order),
        "schema": "mlb_predictor.prediction_snapshot.v2",
        "values": list(snapshot.values),
    }
    body["sha256"] = canonical_hash(body)
    return body


def _snapshot_from_document(
    document: Mapping[str, Any],
    *,
    game_pk: int,
    official_start_utc: datetime,
    model_version: str,
) -> FeatureSnapshot:
    required = {
        "feature_observation_ids",
        "feature_schema",
        "game_pk",
        "imputation_sources",
        "max_available_at",
        "missing_codes",
        "model_version",
        "official_start_utc",
        "order",
        "schema",
        "sha256",
        "values",
    }
    if set(document) != required:
        raise ArtifactError("feature snapshot schema mismatch")
    body = {key: document[key] for key in required - {"sha256"}}
    if not isinstance(document["sha256"], str) or canonical_hash(body) != document["sha256"]:
        raise ArtifactError("feature snapshot hash mismatch")
    expected_start = official_start_utc.astimezone(UTC).isoformat()
    if (
        document["schema"] != "mlb_predictor.prediction_snapshot.v2"
        or document["feature_schema"] != "mlb_predictor.team_features.v1"
        or document["game_pk"] != game_pk
        or document["official_start_utc"] != expected_start
        or document["model_version"] != model_version
        or document["order"] != list(TEAM_FEATURES)
    ):
        raise ArtifactError("feature snapshot identity mismatch")
    try:
        available_at = datetime.fromisoformat(str(document["max_available_at"]))
        if available_at.tzinfo is None or available_at.utcoffset() is None:
            raise ValueError
        return FeatureSnapshot(
            values=tuple(document["values"]),
            order=tuple(document["order"]),
            feature_observation_ids=tuple(document["feature_observation_ids"]),
            max_available_at=available_at.astimezone(UTC),
            missing_codes=tuple(document["missing_codes"]),
            imputation_sources=dict(document["imputation_sources"]),
        )
    except (TypeError, ValueError, ContractViolationError) as error:
        raise ArtifactError("feature snapshot is invalid") from error
