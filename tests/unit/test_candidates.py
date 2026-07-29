from __future__ import annotations

from mlb_predictor.modeling.candidates import (
    BUNDLE_ORDER,
    C_GRID,
    WINDOWS,
    candidate_bundles,
    enumerate_candidates,
    select_candidate,
)


def test_candidate_availability_produces_sealed_12_24_and_48_counts() -> None:
    assert candidate_bundles(context_eligible=False, starter_eligible=False) == ("T",)
    assert candidate_bundles(context_eligible=True, starter_eligible=False) == ("T", "TC")
    assert candidate_bundles(context_eligible=False, starter_eligible=True) == ("T", "TS")
    assert candidate_bundles(context_eligible=True, starter_eligible=True) == BUNDLE_ORDER

    assert len(enumerate_candidates(context_eligible=False, starter_eligible=False)) == 12
    assert len(enumerate_candidates(context_eligible=True, starter_eligible=False)) == 24
    assert len(enumerate_candidates(context_eligible=False, starter_eligible=True)) == 24
    assert len(enumerate_candidates()) == 48


def test_complete_equal_loss_tie_order_is_bundle_window_then_c() -> None:
    candidates = enumerate_candidates()
    candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
    expected_ids = tuple(
        f"{bundle}-{window}-{c:g}" for bundle in BUNDLE_ORDER for window in WINDOWS for c in C_GRID
    )

    assert candidate_ids == expected_ids
    assert len(candidate_ids) == len(set(candidate_ids))
    for position, candidate in enumerate(candidates):
        assert (
            select_candidate((entry, 0.5) for entry in reversed(candidates[position:])) == candidate
        )


def test_loss_is_rounded_to_twelve_decimals_before_tie_breaking() -> None:
    first, second = enumerate_candidates()[:2]

    assert select_candidate(((second, 0.1234567890121), (first, 0.1234567890124))) == first
