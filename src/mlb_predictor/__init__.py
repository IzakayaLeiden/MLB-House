"""Deterministic, point-in-time MLB game prediction contracts."""

from .contracts import (
    EXCLUDED_GAME_TYPES,
    INCLUDED_GAME_TYPES,
    FeatureRequest,
    FeatureSnapshot,
    GameStatus,
    ModelRow,
    PopulationGame,
    PopulationRequest,
    PopulationSnapshot,
    PredictionRow,
    WarningCode,
)

__all__ = [
    "EXCLUDED_GAME_TYPES",
    "INCLUDED_GAME_TYPES",
    "FeatureRequest",
    "FeatureSnapshot",
    "GameStatus",
    "ModelRow",
    "PopulationGame",
    "PopulationRequest",
    "PopulationSnapshot",
    "PredictionRow",
    "WarningCode",
]

__version__ = "0.1.0"
