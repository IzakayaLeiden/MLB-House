"""Assembly of deterministic, fixed-order model feature vectors."""

from __future__ import annotations

import math
from array import array
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from mlb_predictor.features.context import CONTEXT_FEATURE_NAMES, build_context_features
from mlb_predictor.features.starter import (
    STARTER_MISSING_CODE,
    STARTER_SIDE_FEATURE_NAMES,
    build_starter_features,
)
from mlb_predictor.features.team import (
    ELIGIBLE_GAME_TYPES,
    TEAM_ROLLING_MISSING_CODE,
    TEAM_SEASON_MISSING_CODE,
    TEAM_SIDE_FEATURE_NAMES,
    build_team_features,
    team_feature_sources,
)

TEAM_FEATURE_NAMES = tuple(
    f"{side}_{name}" for side in ("home", "away") for name in TEAM_SIDE_FEATURE_NAMES
)
STARTER_FEATURE_NAMES = tuple(
    f"{side}_{name}" for side in ("home", "away") for name in STARTER_SIDE_FEATURE_NAMES
)
TC_FEATURE_NAMES = TEAM_FEATURE_NAMES + CONTEXT_FEATURE_NAMES
TS_FEATURE_NAMES = TEAM_FEATURE_NAMES + STARTER_FEATURE_NAMES
TCS_FEATURE_NAMES = TEAM_FEATURE_NAMES + CONTEXT_FEATURE_NAMES + STARTER_FEATURE_NAMES
FEATURE_NAMES_BY_BUNDLE = {
    "T": TEAM_FEATURE_NAMES,
    "TC": TC_FEATURE_NAMES,
    "TS": TS_FEATURE_NAMES,
    "TCS": TCS_FEATURE_NAMES,
}


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """A model-ready float64 vector and only pregame feature-observation lineage."""

    names: tuple[str, ...]
    values: tuple[float, ...]
    feature_observation_ids: tuple[str, ...]
    missing_codes: tuple[str, ...]
    imputation_sources: tuple[str, ...]

    @property
    def vector(self) -> array:
        result = array("d", self.values)
        if result.itemsize != 8:
            raise RuntimeError("FLOAT64_UNAVAILABLE")
        return result

    @property
    def dtype(self) -> str:
        return "float64"


class FeaturePipeline:
    """Build T/C/S features without accepting current population metadata as lineage."""

    def __init__(self, bundle: str = "TCS") -> None:
        if bundle not in FEATURE_NAMES_BY_BUNDLE:
            raise ValueError(f"UNKNOWN_FEATURE_BUNDLE:{bundle}")
        self.bundle = bundle
        self.feature_names = FEATURE_NAMES_BY_BUNDLE[bundle]

    def build(
        self,
        *,
        target: Mapping[str, Any] | Any,
        team_history: Iterable[Mapping[str, Any] | Any],
        starter_history: Iterable[Mapping[str, Any] | Any],
        schedule: Iterable[Mapping[str, Any] | Any],
        home_starter_id: int | str | None,
        away_starter_id: int | str | None,
        live: bool = False,
    ) -> FeatureVector:
        """Build one row from cutoff-filtered component records."""
        start = self._required(target, "official_start_utc")
        season = self._required(target, "season")
        game_type = self._required(target, "game_type")
        if game_type not in ELIGIBLE_GAME_TYPES:
            raise ValueError("CONTEXT_TARGET_GAME_TYPE_INVALID")
        team_games = tuple(team_history)
        starter_games = tuple(starter_history) if "S" in self.bundle else ()
        scheduled_games = tuple(schedule) if "C" in self.bundle else ()
        home = build_team_features(
            team_id=self._required(target, "home_team_id"),
            target_start_utc=start,
            target_season=season,
            history=team_games,
        )
        away = build_team_features(
            team_id=self._required(target, "away_team_id"),
            target_start_utc=start,
            target_season=season,
            history=team_games,
        )
        parts: dict[str, tuple[float, ...]] = {
            "T": home.values() + away.values(),
        }
        if "C" in self.bundle:
            context = build_context_features(
                target=target, team_history=team_games, schedule=scheduled_games, live=live
            )
            parts["C"] = context.values()
        if "S" in self.bundle:
            home_starter = build_starter_features(
                starter_id=home_starter_id,
                target_start_utc=start,
                target_season=season,
                history=starter_games,
                live=live,
            )
            away_starter = build_starter_features(
                starter_id=away_starter_id,
                target_start_utc=start,
                target_season=season,
                history=starter_games,
                live=live,
            )
            parts["S"] = home_starter.values() + away_starter.values()
        selected = tuple(value for component in self.bundle for value in parts[component])
        codes = set()
        if home.win_pct_30_missing:
            codes.add(TEAM_ROLLING_MISSING_CODE)
        if home.win_pct_season_missing:
            codes.add(TEAM_SEASON_MISSING_CODE)
        if away.win_pct_30_missing:
            codes.add(TEAM_ROLLING_MISSING_CODE)
        if away.win_pct_season_missing:
            codes.add(TEAM_SEASON_MISSING_CODE)
        if "S" in self.bundle and (home_starter.era_10_missing or away_starter.era_10_missing):
            codes.add(STARTER_MISSING_CODE)
        if "C" in self.bundle:
            codes.update(context.warnings)
        if "S" in self.bundle:
            codes.update(home_starter.warnings)
            codes.update(away_starter.warnings)
        values = tuple(float(value) for value in selected)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("FEATURE_VECTOR_NONFINITE")
        observations = self._observation_ids(
            self._selected_records(
                team_history=team_games,
                home_team_id=self._required(target, "home_team_id"),
                away_team_id=self._required(target, "away_team_id"),
                target_start_utc=start,
                target_season=season,
            )
        )
        return FeatureVector(
            names=self.feature_names,
            values=values,
            feature_observation_ids=observations,
            missing_codes=tuple(sorted(codes)),
            imputation_sources=tuple(sorted(codes)),
        )

    @staticmethod
    def _required(record: Mapping[str, Any] | Any, name: str) -> Any:
        value = record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)
        if value is None:
            raise ValueError(f"FEATURE_REQUIRED_FIELD_MISSING:{name}")
        return value

    @staticmethod
    def _reject_population_lineage(observation_ids: Iterable[str]) -> None:
        # A PopulationSnapshot is display/routing metadata, never model evidence.
        for item in observation_ids:
            if not isinstance(item, str):
                raise TypeError("FEATURE_LINEAGE_ID_INVALID")
            if item.startswith("population:"):
                raise ValueError("POPULATION_SNAPSHOT_IN_MODEL_LINEAGE")

    def _selected_records(
        self,
        *,
        team_history: tuple[Mapping[str, Any] | Any, ...],
        home_team_id: int | str,
        away_team_id: int | str,
        target_start_utc: Any,
        target_season: Any,
    ) -> tuple[Mapping[str, Any] | Any, ...]:
        """Return TEAM records selected by the same thresholded aggregate as its values."""
        if not isinstance(target_season, int) or isinstance(target_season, bool):
            return ()
        return (
            *team_feature_sources(
                team_id=home_team_id,
                target_start_utc=target_start_utc,
                target_season=target_season,
                history=team_history,
            ),
            *team_feature_sources(
                team_id=away_team_id,
                target_start_utc=target_start_utc,
                target_season=target_season,
                history=team_history,
            ),
        )

    @classmethod
    def _observation_ids(cls, records: Iterable[Mapping[str, Any] | Any]) -> tuple[str, ...]:
        identifiers: list[str] = []
        for record in records:
            plural = cls._value(record, "observation_ids")
            singular = cls._value(record, "observation_id")
            if plural is not None:
                if isinstance(plural, str):
                    raise TypeError("FEATURE_LINEAGE_ID_INVALID")
                try:
                    identifiers.extend(plural)
                except TypeError as error:
                    raise TypeError("FEATURE_LINEAGE_ID_INVALID") from error
            if singular is not None:
                identifiers.append(singular)
        cls._reject_population_lineage(identifiers)
        return tuple(sorted(set(identifiers)))

    @staticmethod
    def _value(record: Mapping[str, Any] | Any, name: str) -> Any:
        return record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)
