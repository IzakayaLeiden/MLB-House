"""Deterministic TEAM rows and live TEAM vectors from canonical final games."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import cast

from mlb_predictor.contracts import INCLUDED_GAME_TYPE_SET
from mlb_predictor.data.historical import HistoricalGame
from mlb_predictor.features.team import (
    TEAM_ROLLING_MISSING_CODE,
    TEAM_SEASON_MISSING_CODE,
    build_team_features,
    team_feature_sources,
)
from mlb_predictor.modeling.candidates import TEAM_FEATURES


@dataclass(frozen=True, slots=True)
class HistoricalTeamRow:
    """Serialization-ready TEAM training row with source observation lineage."""

    game_pk: int
    official_start_utc: datetime
    season: int
    game_type: str
    away_team_id: int
    away_team_name: str
    home_team_id: int
    home_team_name: str
    values: tuple[float, ...]
    feature_names: tuple[str, ...]
    home_win: int
    feature_game_pks: tuple[int, ...]
    feature_observation_ids: tuple[str, ...]
    feature_request_hashes: tuple[str, ...]
    target_observation_ids: tuple[str, ...]
    target_request_hashes: tuple[str, ...]
    missing_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.feature_names != TEAM_FEATURES or len(self.values) != len(TEAM_FEATURES):
            raise ValueError("historical TEAM row feature order must match TEAM_FEATURES")
        if self.home_win not in (0, 1):
            raise ValueError("home_win must be 0 or 1")
        if self.official_start_utc.tzinfo is None:
            raise ValueError("official_start_utc must be timezone-aware")

    def as_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["official_start_utc"] = self.official_start_utc.isoformat()
        return value


def build_historical_team_rows(games: Iterable[HistoricalGame]) -> tuple[HistoricalTeamRow, ...]:
    """Build exact TEAM rows, batching identical starts to prevent leakage.

    Finals with the same official start instant are all featurized before either
    team's result is admitted into history.
    """
    ordered = tuple(sorted(games, key=lambda game: (game.official_start_utc, game.game_pk)))
    if any(game.completed_at is None for game in ordered):
        raise ValueError("HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE")
    _validate_unique_games(ordered)
    history: dict[int, list[dict[str, object]]] = defaultdict(list)
    rows: list[HistoricalTeamRow] = []
    index = 0
    while index < len(ordered):
        start = ordered[index].official_start_utc
        end = index + 1
        while end < len(ordered) and ordered[end].official_start_utc == start:
            end += 1
        batch = ordered[index:end]
        rows.extend(_row_for_game(game, history) for game in batch)
        for game in batch:
            history[game.home_team_id].append(_side_history(game, home=True))
            history[game.away_team_id].append(_side_history(game, home=False))
        index = end
    return tuple(rows)


def live_team_vector(
    game: HistoricalGame,
    prior_finals: Iterable[HistoricalGame],
) -> tuple[float, ...]:
    """Return the exact live TEAM vector using only prior final canonical games."""
    history = _history_from_finals(prior_finals, game.official_start_utc)
    return _values_for_game(game, history)


def build_live_team_vector(
    *,
    game_pk: int,
    official_start_utc: datetime,
    season: int,
    game_type: str,
    home_team_id: int,
    away_team_id: int,
    prior_finals: Iterable[HistoricalGame],
) -> tuple[float, ...]:
    """Live API for a scheduled game when no final score/lineage exists yet."""
    if game_pk <= 0 or season <= 0:
        raise ValueError("live game identifiers must be positive")
    if game_type not in INCLUDED_GAME_TYPE_SET:
        raise ValueError("LIVE_TARGET_GAME_TYPE_INELIGIBLE")
    history = _history_from_finals(prior_finals, official_start_utc)
    return _values_for_target(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        official_start_utc=official_start_utc,
        season=season,
        history=history,
    )


def _row_for_game(
    game: HistoricalGame, history: Mapping[int, list[dict[str, object]]]
) -> HistoricalTeamRow:
    values = _values_for_game(game, history)
    sources = _feature_sources_for_game(game, history)
    missing_codes = _missing_codes(values)
    return HistoricalTeamRow(
        game_pk=game.game_pk,
        official_start_utc=game.official_start_utc,
        season=game.season,
        game_type=game.game_type,
        away_team_id=game.away_team_id,
        away_team_name=game.away_team_name,
        home_team_id=game.home_team_id,
        home_team_name=game.home_team_name,
        values=values,
        feature_names=TEAM_FEATURES,
        home_win=int(game.home_score > game.away_score),
        feature_game_pks=tuple(_unique(cast(int, source["game_pk"]) for source in sources)),
        feature_observation_ids=tuple(
            _unique(
                observation_id
                for source in sources
                for observation_id in cast(tuple[str, ...], source["observation_ids"])
            )
        ),
        feature_request_hashes=tuple(
            _unique(
                request_hash
                for source in sources
                for request_hash in cast(tuple[str, ...], source["request_hashes"])
            )
        ),
        target_observation_ids=game.observation_ids,
        target_request_hashes=game.request_hashes,
        missing_codes=missing_codes,
    )


def _values_for_game(
    game: HistoricalGame, history: Mapping[int, list[dict[str, object]]]
) -> tuple[float, ...]:
    return _values_for_target(
        home_team_id=game.home_team_id,
        away_team_id=game.away_team_id,
        official_start_utc=game.official_start_utc,
        season=game.season,
        history=history,
    )


def _values_for_target(
    *,
    home_team_id: int,
    away_team_id: int,
    official_start_utc: datetime,
    season: int,
    history: Mapping[int, list[dict[str, object]]],
) -> tuple[float, ...]:
    home = build_team_features(
        team_id=home_team_id,
        target_start_utc=official_start_utc,
        target_season=season,
        history=history.get(home_team_id, ()),
    )
    away = build_team_features(
        team_id=away_team_id,
        target_start_utc=official_start_utc,
        target_season=season,
        history=history.get(away_team_id, ()),
    )
    return home.values() + away.values()


def _history_from_finals(
    finals: Iterable[HistoricalGame], target_start: datetime
) -> dict[int, list[dict[str, object]]]:
    history: dict[int, list[dict[str, object]]] = defaultdict(list)
    for game in finals:
        if game.completed_at is None:
            raise ValueError("HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE")
        if game.official_start_utc >= target_start or game.completed_at >= target_start:
            continue
        history[game.home_team_id].append(_side_history(game, home=True))
        history[game.away_team_id].append(_side_history(game, home=False))
    return history


def _side_history(game: HistoricalGame, *, home: bool) -> dict[str, object]:
    scored = game.home_score if home else game.away_score
    allowed = game.away_score if home else game.home_score
    team_id = game.home_team_id if home else game.away_team_id
    return {
        "game_pk": game.game_pk,
        "official_start_utc": game.official_start_utc,
        "completed_at": game.completed_at,
        "season": game.season,
        "game_type": game.game_type,
        "team_id": team_id,
        "final": True,
        "won": scored > allowed,
        "runs_scored": scored,
        "runs_allowed": allowed,
        "observation_ids": game.observation_ids,
        "request_hashes": game.request_hashes,
    }


def _missing_codes(values: tuple[float, ...]) -> tuple[str, ...]:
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


def _validate_unique_games(games: Iterable[HistoricalGame]) -> None:
    seen: set[int] = set()
    for game in games:
        if game.game_pk in seen:
            raise ValueError("duplicate game_pk in historical games")
        seen.add(game.game_pk)


def _feature_sources_for_game(
    game: HistoricalGame, history: Mapping[int, list[dict[str, object]]]
) -> tuple[dict[str, object], ...]:
    sources = (
        *team_feature_sources(
            team_id=game.home_team_id,
            target_start_utc=game.official_start_utc,
            target_season=game.season,
            history=history.get(game.home_team_id, ()),
        ),
        *team_feature_sources(
            team_id=game.away_team_id,
            target_start_utc=game.official_start_utc,
            target_season=game.season,
            history=history.get(game.away_team_id, ()),
        ),
    )
    return tuple(cast(dict[str, object], source) for source in sources)


def _unique[T](values: Iterable[T]) -> tuple[T, ...]:
    return tuple(dict.fromkeys(values))
