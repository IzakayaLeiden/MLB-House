"""Stable text presentation for prediction command results."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TextIO

COLUMNS = (
    "game_pk",
    "start_time",
    "away_team",
    "home_team",
    "away_win_probability",
    "home_win_probability",
    "predicted_winner",
    "warnings",
    "model_version",
    "status",
)
NA = "N/A"


@dataclass(frozen=True, slots=True)
class PresentedPrediction:
    game_pk: int
    start_time: datetime | None
    away_team: str
    home_team: str
    home_win_probability: float | None
    warnings: tuple[str, ...]
    model_version: str | None
    status: str
    available: bool = True


def format_prediction(row: PresentedPrediction) -> tuple[str, ...]:
    """Return the fixed ten-column representation for one eligible game."""
    warnings = "|".join(sorted(set(row.warnings))) if row.warnings else "none"
    if not row.available or row.home_win_probability is None:
        probability_values = (NA, NA, NA)
        model_version = NA
    else:
        home_probability = row.home_win_probability
        away_probability = 1.0 - home_probability
        winner = row.home_team if home_probability >= 0.5 else row.away_team
        probability_values = (
            _probability(away_probability),
            _probability(home_probability),
            winner,
        )
        model_version = row.model_version or NA
    return (
        str(row.game_pk),
        _timestamp(row.start_time),
        row.away_team or NA,
        row.home_team or NA,
        *probability_values,
        warnings,
        model_version,
        row.status,
    )


def write_predictions(rows: Iterable[PresentedPrediction], stream: TextIO) -> None:
    """Write the UTF-8 TSV command surface without changing column order."""
    stream.write("\t".join(COLUMNS) + "\n")
    stream.writelines("\t".join(format_prediction(row)) + "\n" for row in rows)


def write_no_games(stream: TextIO) -> None:
    """Write the prescribed empty-slate result."""
    stream.write("\t".join(COLUMNS) + "\n")
    stream.write("NO_GAMES\n")


def _timestamp(value: datetime | None) -> str:
    if value is None:
        return NA
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("prediction timestamp must be timezone-aware")
    return value.isoformat(timespec="seconds")


def _probability(value: float) -> str:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("prediction probability must be finite and within [0, 1]")
    return repr(value)
