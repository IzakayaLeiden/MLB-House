"""Sealed logistic-regression candidate enumeration and selection ordering."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from decimal import Decimal

C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
WINDOWS: tuple[int, ...] = (3, 5, 8)
BUNDLE_ORDER: tuple[str, ...] = ("T", "TC", "TS", "TCS")
RANDOM_STATE = 20260724
LOGISTIC_REGRESSION_PARAMETERS: dict[str, object] = {
    "penalty": "l2",
    "dual": False,
    "solver": "liblinear",
    "tol": 1e-8,
    "fit_intercept": True,
    "intercept_scaling": 1,
    "class_weight": None,
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}

TEAM_FEATURES: tuple[str, ...] = (
    "home_team_win_pct_30",
    "home_team_win_pct_30_missing",
    "home_team_run_diff_pg_30",
    "home_team_run_diff_pg_30_missing",
    "home_team_win_pct_season",
    "home_team_win_pct_season_missing",
    "away_team_win_pct_30",
    "away_team_win_pct_30_missing",
    "away_team_run_diff_pg_30",
    "away_team_run_diff_pg_30_missing",
    "away_team_win_pct_season",
    "away_team_win_pct_season_missing",
)
CONTEXT_FEATURES: tuple[str, ...] = (
    "home_rest_days",
    "home_rest_days_missing",
    "away_rest_days",
    "away_rest_days_missing",
    "is_doubleheader",
    "is_postseason",
)
STARTER_FEATURES: tuple[str, ...] = (
    "home_starter_era_10",
    "home_starter_era_10_missing",
    "home_starter_whip_10",
    "home_starter_whip_10_missing",
    "away_starter_era_10",
    "away_starter_era_10_missing",
    "away_starter_whip_10",
    "away_starter_whip_10_missing",
)


@dataclass(frozen=True, slots=True)
class Candidate:
    bundle: str
    window: int
    c: float

    @property
    def candidate_id(self) -> str:
        return f"{self.bundle}-{self.window}-{_format_c(self.c)}"

    @property
    def feature_names(self) -> tuple[str, ...]:
        names = TEAM_FEATURES
        if "C" in self.bundle:
            names += CONTEXT_FEATURES
        if "S" in self.bundle:
            names += STARTER_FEATURES
        return names

    @property
    def estimator_parameters(self) -> dict[str, object]:
        return {**LOGISTIC_REGRESSION_PARAMETERS, "C": self.c}

    def as_lock_value(self) -> dict[str, object]:
        value = asdict(self)
        value["id"] = self.candidate_id
        value["features"] = list(self.feature_names)
        value["estimator"] = self.estimator_parameters
        return value


def _format_c(value: float) -> str:
    formatted = format(Decimal(str(value)).normalize(), "f")
    return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted


def candidate_bundles(*, context_eligible: bool, starter_eligible: bool) -> tuple[str, ...]:
    """Return allowed bundles without silently replacing unavailable groups."""
    bundles = ["T"]
    if context_eligible:
        bundles.append("TC")
    if starter_eligible:
        bundles.append("TS")
    if context_eligible and starter_eligible:
        bundles.append("TCS")
    return tuple(bundles)


def enumerate_candidates(
    *, context_eligible: bool = True, starter_eligible: bool = True
) -> tuple[Candidate, ...]:
    """Enumerate candidates in the immutable bundle/window/C order."""
    return tuple(
        Candidate(bundle=bundle, window=window, c=c)
        for bundle in candidate_bundles(
            context_eligible=context_eligible,
            starter_eligible=starter_eligible,
        )
        for window in WINDOWS
        for c in C_GRID
    )


def selection_key(candidate: Candidate, loss: float) -> tuple[float, int, int, int, str]:
    """Key for the sealed 12-decimal loss tie rule."""
    return (
        round(loss, 12),
        BUNDLE_ORDER.index(candidate.bundle),
        WINDOWS.index(candidate.window),
        C_GRID.index(candidate.c),
        candidate.candidate_id,
    )


def select_candidate(losses: Iterable[tuple[Candidate, float]]) -> Candidate:
    """Choose the unique best candidate under the sealed deterministic order."""
    values = tuple(losses)
    if not values:
        raise ValueError("at least one candidate loss is required")
    return min(values, key=lambda item: selection_key(*item))[0]
