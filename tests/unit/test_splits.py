from __future__ import annotations

import pytest

from mlb_predictor.modeling.splits import (
    ELIGIBLE_GAME_TYPES,
    ROLLING_ORIGIN_FOLDS,
    final_refit_bounds,
    final_refit_rows,
    rolling_origin_folds,
)


def test_sealed_rolling_origin_schedule_contains_exactly_nine_folds() -> None:
    assert tuple(
        (fold.window, fold.train_start_season, fold.train_end_season, fold.validation_season)
        for fold in ROLLING_ORIGIN_FOLDS
    ) == (
        (3, 2019, 2021, 2022),
        (3, 2020, 2022, 2023),
        (3, 2021, 2023, 2024),
        (5, 2017, 2021, 2022),
        (5, 2018, 2022, 2023),
        (5, 2019, 2023, 2024),
        (8, 2014, 2021, 2022),
        (8, 2015, 2022, 2023),
        (8, 2016, 2023, 2024),
    )
    assert tuple(fold.train_seasons for fold in rolling_origin_folds(3)) == (
        (2019, 2020, 2021),
        (2020, 2021, 2022),
        (2021, 2022, 2023),
    )
    assert all(fold.validation_season <= 2024 for fold in ROLLING_ORIGIN_FOLDS)


@pytest.mark.parametrize(
    ("window", "expected"),
    [(3, (2022, 2024)), (5, (2020, 2024)), (8, (2017, 2024))],
)
def test_final_refit_bounds_are_sealed_before_2025(window: int, expected: tuple[int, int]) -> None:
    assert final_refit_bounds(window) == expected


def test_final_refit_rows_exclude_2025_and_keep_only_eligible_rows_in_game_pk_order() -> None:
    rows = [
        {
            "game_pk": 500 + index,
            "season": 2024,
            "game_type": game_type,
            "decided": True,
            "required_lineage": True,
        }
        for index, game_type in enumerate(sorted(ELIGIBLE_GAME_TYPES), start=1)
    ] + [
        {"game_pk": 1, "season": 2025, "game_type": "R", "decided": True, "required_lineage": True},
        {"game_pk": 2, "season": 2024, "game_type": "S", "decided": True, "required_lineage": True},
        {
            "game_pk": 3,
            "season": 2024,
            "game_type": "R",
            "decided": False,
            "required_lineage": True,
        },
        {
            "game_pk": 4,
            "season": 2024,
            "game_type": "R",
            "decided": True,
            "required_lineage": False,
        },
        {
            "game_pk": 999,
            "season": 2021,
            "game_type": "R",
            "decided": True,
            "required_lineage": True,
        },
    ]

    selected = final_refit_rows(reversed(rows), 3)

    assert tuple(row["game_pk"] for row in selected) == tuple(range(501, 506))
    assert all(row["season"] != 2025 for row in selected)


def test_unsupported_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported window"):
        rolling_origin_folds(4)
    with pytest.raises(ValueError, match="unsupported window"):
        final_refit_bounds(4)
