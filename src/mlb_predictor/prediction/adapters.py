"""Concrete runtime adapters for the live prediction service."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from importlib import resources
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
    ModelResourceCorruptError,
    ModelUnavailableError,
    PredictionUnavailableError,
    TimestampError,
)
from ..features.historical import build_live_team_vector
from ..features.team import TEAM_ROLLING_MISSING_CODE, TEAM_SEASON_MISSING_CODE
from ..mlb.client import FetchResult, MlbClientError, MlbStatsClient, RetryPolicy
from ..modeling.artifact import ArtifactError as ArtifactDocumentError
from ..modeling.artifact import canonical_hash, read_json, write_new_json
from ..modeling.candidates import TEAM_FEATURES
from ..modeling.runtime import PromotedBundle, RuntimeModel
from .service import PredictionPort


class RuntimePredictionAdapter(PredictionPort):
    """Stats API, immutable snapshot cache, and promoted runtime model boundary."""

    def __init__(
        self,
        config: PredictorConfig,
        *,
        bundle_root: str | Path | None = None,
        state_root: str | Path | None = None,
        client: MlbStatsClient | None = None,
    ) -> None:
        if state_root is None:
            raise ArtifactError("writable runtime state root is required")
        self._state_root = Path(state_root)
        _reject_overlapping_roots(bundle_root, self._state_root)
        self._model, self._version = _load_promoted(bundle_root)
        if self._model.feature_names != TEAM_FEATURES:
            raise ArtifactError("promoted model feature order must be exactly TEAM_FEATURES")
        self._snapshots, self._observations = _prepare_runtime_state(
            self._state_root, self._version
        )
        self._client = client or MlbStatsClient(
            timeout=config.api.retry.timeout_seconds,
            base_url=config.api.base_url,
            retry_policy=RetryPolicy(max_retries=config.api.retry.max_retries),
        )

    def population(
        self, start: datetime, end: datetime, zone: ZoneInfo
    ) -> Iterable[Mapping[str, Any]]:
        try:
            result = self._client.fetch(
                "schedule",
                {
                    "startDate": start.date(),
                    "endDate": end.date(),
                    "sportId": 1,
                    "gameType": "R,F,D,L,W",
                },
            )
        except MlbClientError as error:
            raise ArtifactError("population schedule acquisition failed") from error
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
        game_pk = _positive_json_int(game_pk, "gamePk")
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
            if snapshot.order != TEAM_FEATURES or snapshot.order != self._model.feature_names:
                raise ArtifactError("cached feature order does not match promoted TEAM model")
            snapshot.require_before(official_start.astimezone(UTC))
        except TimestampError as error:
            raise ArtifactError("cached feature evidence is not before official start") from error
        return snapshot

    def acquire_feature(self, game_pk: int, official_start: datetime) -> FeatureSnapshot:
        game_pk = _positive_json_int(game_pk, "gamePk")
        if official_start.tzinfo is None or official_start.utcoffset() is None:
            raise PredictionUnavailableError("official start must be timezone-aware")
        start_utc = official_start.astimezone(UTC)
        path = self._snapshot_path(game_pk, self._version)
        if path.exists():
            snapshot = self.cached_feature(game_pk, self._version, start_utc)
            if snapshot is None:
                raise ArtifactError("cached feature is missing")
            return snapshot

        try:
            feed_result = self._client.fetch("game_feed", {"gamePk": game_pk})
        except MlbClientError as error:
            raise PredictionUnavailableError("target game feed is unavailable") from error
        target = _target_game(feed_result.payload, game_pk, start_utc)
        feed_observation = self._record_pregame_observation(feed_result, start_utc)

        try:
            history_result = self._client.fetch(
                "schedule",
                {
                    "sportId": "1",
                    "startDate": date(target["season"] - 1, 1, 1).isoformat(),
                    "endDate": (start_utc.date() - timedelta(days=1)).isoformat(),
                    "gameType": "R,F,D,L,W",
                    "hydrate": "linescore",
                },
            )
        except MlbClientError as error:
            raise PredictionUnavailableError("historical schedule is unavailable") from error
        history_observation = self._record_pregame_observation(history_result, start_utc)
        history_receipt: ObservationReceipt = history_observation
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
        try:
            write_new_json(
                path,
                _snapshot_document(
                    snapshot,
                    game_pk=game_pk,
                    official_start_utc=start_utc,
                    model_version=self._version,
                ),
            )
        except ArtifactDocumentError as error:
            raise ArtifactError("feature snapshot could not be persisted") from error
        return snapshot

    def predict(self, feature_snapshot: FeatureSnapshot) -> float:
        if not isinstance(feature_snapshot, FeatureSnapshot):
            raise ArtifactError("runtime requires a FeatureSnapshot")
        if feature_snapshot.order != self._model.feature_names:
            raise ArtifactError("feature snapshot order does not match promoted model")
        try:
            return self._model.predict_home_probability(feature_snapshot.values)
        except ArtifactDocumentError as error:
            raise ArtifactError("promoted model prediction failed") from error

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
        if _positive_json_int(game.get("pk"), "target gamePk") != game_pk:
            raise ValueError("game feed does not match requested game")
        feed_start = _parse_feed_start(datetime_data.get("dateTime"))
        if feed_start != official_start_utc:
            raise ValueError("game feed start does not match population start")
    except (TypeError, ValueError) as error:
        raise PredictionUnavailableError(
            "game feed target metadata does not match population"
        ) from error
    game_type = game.get("type")
    if type(game_type) is not str or game_type not in INCLUDED_GAME_TYPE_SET:
        raise PredictionUnavailableError("target game type is not eligible")
    if status.get("abstractGameState") != "Preview":
        raise PredictionUnavailableError("target game is not in pregame state")
    try:
        season = _season_string(game.get("season"))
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


def _positive_json_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive JSON integer")
    return value


def _team_id(value: Any, side: str) -> int:
    if not isinstance(value, Mapping):
        raise TypeError(f"{side} team is missing")
    return _positive_json_int(value.get("id"), f"{side} team id")


def _season_string(value: Any) -> int:
    if (
        not isinstance(value, str)
        or len(value) != 4
        or not value.isascii()
        or not value.isdecimal()
    ):
        raise ValueError("target season must be a four-digit decimal string")
    season = int(value)
    if season <= 0:
        raise ValueError("target season must be positive")
    return season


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
    config: PredictorConfig,
    *,
    bundle_root: str | Path | None = None,
    state_root: str | Path | None = None,
) -> RuntimePredictionAdapter:
    return RuntimePredictionAdapter(
        config,
        bundle_root=bundle_root,
        state_root=state_root,
    )


def _reject_overlapping_roots(bundle_root: str | Path | None, state_root: Path) -> None:
    if bundle_root is None:
        return
    bundle = Path(bundle_root).resolve(strict=False)
    state = state_root.resolve(strict=False)
    if bundle == state or bundle in state.parents or state in bundle.parents:
        raise ArtifactError("bundle_root and state_root must not overlap")


def _prepare_runtime_state(state_root: Path, model_version: str) -> tuple[Path, ObservationStore]:
    snapshots = state_root / "prediction-snapshots"
    observation_root = state_root / "live-observations"
    observation_store = ObservationStore(observation_root)
    namespaces = (
        state_root,
        snapshots,
        snapshots / sha256(model_version.encode("ascii")).hexdigest(),
        observation_store.observations_root,
        observation_store.request_cache_root,
        observation_store.index_root,
    )
    try:
        for namespace in namespaces:
            namespace.mkdir(parents=True, exist_ok=True)
            if not namespace.is_dir():
                raise ArtifactError(f"runtime state namespace is not a directory: {namespace}")
    except OSError as error:
        raise ArtifactError("runtime state namespace is unavailable") from error
    return snapshots, observation_store


def _load_promoted(bundle_root: str | Path | None) -> tuple[RuntimeModel, str]:
    try:
        if bundle_root is not None:
            bundle = PromotedBundle.load(bundle_root)
        else:
            package_bundle = resources.files("mlb_predictor").joinpath("resources", "model")
            with resources.as_file(package_bundle) as root:
                bundle = PromotedBundle.load(root)
    except ArtifactDocumentError as error:
        if isinstance(error.__cause__, FileNotFoundError):
            raise ModelUnavailableError("no promoted model is installed") from error
        raise ModelResourceCorruptError("promoted bundle is invalid") from error
    except (FileNotFoundError, ModuleNotFoundError, OSError) as error:
        if bundle_root is None:
            raise ModelUnavailableError("no promoted model is installed") from error
        raise ModelResourceCorruptError("promoted bundle is invalid") from error
    return bundle.model, bundle.model_version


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
    try:
        stored_game_pk = _positive_json_int(document["game_pk"], "feature snapshot game_pk")
    except ValueError as error:
        raise ArtifactError("feature snapshot identity mismatch") from error
    if (
        document["schema"] != "mlb_predictor.prediction_snapshot.v2"
        or document["feature_schema"] != "mlb_predictor.team_features.v1"
        or stored_game_pk != game_pk
        or document["official_start_utc"] != expected_start
        or document["model_version"] != model_version
        or document["order"] != list(TEAM_FEATURES)
    ):
        raise ArtifactError("feature snapshot identity mismatch")
    observation_ids = document["feature_observation_ids"]
    missing_codes = document["missing_codes"]
    imputation_sources = document["imputation_sources"]
    if (
        not isinstance(observation_ids, list)
        or not observation_ids
        or any(not isinstance(value, str) or not value for value in observation_ids)
        or not isinstance(missing_codes, list)
        or any(not isinstance(value, str) or not value for value in missing_codes)
        or not isinstance(imputation_sources, Mapping)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in imputation_sources.items()
        )
    ):
        raise ArtifactError("feature snapshot evidence fields are invalid")
    try:
        available_at_value = document["max_available_at"]
        if not isinstance(available_at_value, str):
            raise TypeError
        available_at = datetime.fromisoformat(available_at_value)
        if available_at.tzinfo is None or available_at.utcoffset() is None:
            raise ValueError
        return FeatureSnapshot(
            values=tuple(document["values"]),
            order=tuple(document["order"]),
            feature_observation_ids=tuple(observation_ids),
            max_available_at=available_at.astimezone(UTC),
            missing_codes=tuple(missing_codes),
            imputation_sources=dict(imputation_sources),
        )
    except (TypeError, ValueError, ContractViolationError) as error:
        raise ArtifactError("feature snapshot is invalid") from error
