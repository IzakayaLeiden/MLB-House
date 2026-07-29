"""Deterministic rolling-origin split and final-refit row selection."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

ELIGIBLE_GAME_TYPES = frozenset(("R", "F", "D", "L", "W"))
REFIT_BOUNDS: dict[int, tuple[int, int]] = {
    3: (2022, 2024),
    5: (2020, 2024),
    8: (2017, 2024),
}


@dataclass(frozen=True, slots=True)
class RollingOriginFold:
    """One train/validation split, expressed as inclusive season bounds."""

    window: int
    train_start_season: int
    train_end_season: int
    validation_season: int

    @property
    def train_seasons(self) -> tuple[int, ...]:
        return tuple(range(self.train_start_season, self.train_end_season + 1))


ROLLING_ORIGIN_FOLDS: tuple[RollingOriginFold, ...] = (
    RollingOriginFold(3, 2019, 2021, 2022),
    RollingOriginFold(3, 2020, 2022, 2023),
    RollingOriginFold(3, 2021, 2023, 2024),
    RollingOriginFold(5, 2017, 2021, 2022),
    RollingOriginFold(5, 2018, 2022, 2023),
    RollingOriginFold(5, 2019, 2023, 2024),
    RollingOriginFold(8, 2014, 2021, 2022),
    RollingOriginFold(8, 2015, 2022, 2023),
    RollingOriginFold(8, 2016, 2023, 2024),
)


def rolling_origin_folds(window: int | None = None) -> tuple[RollingOriginFold, ...]:
    """Return the sealed nine folds, optionally restricted to one window."""
    if window is None:
        return ROLLING_ORIGIN_FOLDS
    if window not in REFIT_BOUNDS:
        raise ValueError(f"unsupported window: {window}")
    return tuple(fold for fold in ROLLING_ORIGIN_FOLDS if fold.window == window)


def final_refit_bounds(window: int) -> tuple[int, int]:
    """Return inclusive final-refit seasons for a selected window."""
    try:
        return REFIT_BOUNDS[window]
    except KeyError as exc:
        raise ValueError(f"unsupported window: {window}") from exc


def _value(row: Mapping[str, Any] | Any, name: str) -> Any:
    if isinstance(row, Mapping):
        return row[name]
    return getattr(row, name)


def final_refit_rows(
    rows: Iterable[Mapping[str, Any] | Any],
    window: int,
    *,
    eligible: Callable[[Mapping[str, Any] | Any], bool] | None = None,
) -> tuple[Mapping[str, Any] | Any, ...]:
    """Return final-refit rows in the sealed ascending ``game_pk`` order.

    The default predicate deliberately admits only decided eligible-game-type rows
    with required lineage. Callers can provide a stricter sealed predicate, but
    cannot change the season bounds or output order.
    """
    lower, upper = final_refit_bounds(window)

    def default_eligible(row: Mapping[str, Any] | Any) -> bool:
        game_type = _value(row, "game_type")
        decided = _value(row, "decided")
        required_lineage = _value(row, "required_lineage")
        return game_type in ELIGIBLE_GAME_TYPES and bool(decided) and bool(required_lineage)

    predicate = eligible or default_eligible
    included = [
        row for row in rows if lower <= int(_value(row, "season")) <= upper and predicate(row)
    ]
    included.sort(key=lambda row: int(_value(row, "game_pk")))
    game_pks = [int(_value(row, "game_pk")) for row in included]
    if len(game_pks) != len(set(game_pks)):
        raise ValueError("final refit rows contain duplicate game_pk values")
    return tuple(included)
