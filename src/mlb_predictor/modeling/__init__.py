"""Deterministic modeling primitives for MLB home-win prediction."""

from .baseline import HomeWinBaseline, RowSetReceipt
from .candidates import (
    BUNDLE_ORDER,
    C_GRID,
    CONTEXT_FEATURES,
    LOGISTIC_REGRESSION_PARAMETERS,
    RANDOM_STATE,
    STARTER_FEATURES,
    TEAM_FEATURES,
    WINDOWS,
    Candidate,
    candidate_bundles,
    enumerate_candidates,
    select_candidate,
)
from .metrics import (
    EPSILON,
    binary_log_loss,
    clip_probability,
    home_away_probabilities,
    meets_relative_improvement,
)
from .runtime import RuntimeModel, load_runtime_model
from .splits import (
    ELIGIBLE_GAME_TYPES,
    REFIT_BOUNDS,
    ROLLING_ORIGIN_FOLDS,
    RollingOriginFold,
    final_refit_bounds,
    final_refit_rows,
    rolling_origin_folds,
)

__all__ = [
    "BUNDLE_ORDER",
    "CONTEXT_FEATURES",
    "C_GRID",
    "ELIGIBLE_GAME_TYPES",
    "EPSILON",
    "LOGISTIC_REGRESSION_PARAMETERS",
    "RANDOM_STATE",
    "REFIT_BOUNDS",
    "ROLLING_ORIGIN_FOLDS",
    "STARTER_FEATURES",
    "TEAM_FEATURES",
    "WINDOWS",
    "Candidate",
    "HomeWinBaseline",
    "RollingOriginFold",
    "RowSetReceipt",
    "RuntimeModel",
    "binary_log_loss",
    "candidate_bundles",
    "clip_probability",
    "enumerate_candidates",
    "final_refit_bounds",
    "final_refit_rows",
    "home_away_probabilities",
    "load_runtime_model",
    "meets_relative_improvement",
    "rolling_origin_folds",
    "select_candidate",
]
