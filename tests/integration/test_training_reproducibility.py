from __future__ import annotations

import math

import pytest

pytest.importorskip("sklearn")

from mlb_predictor.modeling.artifact import DigestSet, canonical_json_bytes, sha256_hex
from mlb_predictor.modeling.baseline import HomeWinBaseline, RowSetReceipt
from mlb_predictor.modeling.candidates import enumerate_candidates, select_candidate
from mlb_predictor.modeling.evaluate import REPRODUCIBILITY_TOLERANCE, evaluate
from mlb_predictor.modeling.runtime import RuntimeModel
from mlb_predictor.modeling.train import export_canonical_model, fit_final_model, make_refit_rows


@pytest.fixture
def synthetic_final_rows() -> list[dict[str, object]]:
    return [
        {"game_pk": 104, "season": 2024, "label": 1, "values": (1.0, 0.0)},
        {"game_pk": 101, "season": 2022, "label": 0, "values": (0.0, 1.0)},
        {"game_pk": 106, "season": 2024, "label": 0, "values": (0.7, float("nan"))},
        {"game_pk": 102, "season": 2023, "label": 1, "values": (0.9, 0.2)},
        {"game_pk": 105, "season": 2024, "label": 1, "values": (0.8, 0.3)},
        {"game_pk": 103, "season": 2023, "label": 0, "values": (0.1, 0.8)},
        {"game_pk": 999, "season": 2025, "label": 0, "values": (0.0, 0.0)},
    ]


def test_repeated_selection_and_training_are_reproducible(
    synthetic_final_rows: list[dict[str, object]],
) -> None:
    feature_order = ("team_strength", "rest_days")
    candidates = enumerate_candidates()
    losses = tuple((candidate, 0.5) for candidate in reversed(candidates))

    selected_first = select_candidate(losses)
    selected_second = select_candidate(losses)
    refit_first = make_refit_rows(synthetic_final_rows, window=3, feature_order=feature_order)
    refit_second = make_refit_rows(
        reversed(synthetic_final_rows), window=3, feature_order=feature_order
    )
    baseline_first = HomeWinBaseline.fit(refit_first.game_pks, refit_first.labels)
    baseline_second = HomeWinBaseline.fit(
        refit_second.game_pks,
        refit_second.labels,
        expected_receipt=baseline_first.receipt,
    )
    model_first = fit_final_model(refit_first, feature_order)
    model_second = fit_final_model(refit_second, feature_order)

    assert selected_first == selected_second == candidates[0]
    assert refit_first == refit_second
    assert refit_first.game_pks == (101, 102, 103, 104, 105, 106)
    assert 999 not in refit_first.game_pks
    assert refit_first.rowset_sha256 == baseline_first.receipt.rowset_sha256
    assert refit_first.label_sha256 == baseline_first.receipt.label_sha256
    assert baseline_first.receipt == baseline_second.receipt
    receipt_first = {
        "label_sha256": baseline_first.receipt.label_sha256,
        "row_count": baseline_first.receipt.row_count,
        "row_ids": list(baseline_first.receipt.row_ids),
        "rowset_sha256": baseline_first.receipt.rowset_sha256,
    }
    receipt_second = {
        "label_sha256": baseline_second.receipt.label_sha256,
        "row_count": baseline_second.receipt.row_count,
        "row_ids": list(baseline_second.receipt.row_ids),
        "rowset_sha256": baseline_second.receipt.rowset_sha256,
    }
    assert canonical_json_bytes(receipt_first) == canonical_json_bytes(receipt_second)
    assert (
        RowSetReceipt.from_rows(refit_first.game_pks, refit_first.labels) == baseline_first.receipt
    )

    document_first = export_canonical_model(
        model_first,
        schema_hash="a" * 64,
        package_hash="b" * 64,
        game_type_contract_hash="c" * 64,
    )
    document_second = export_canonical_model(
        model_second,
        schema_hash="a" * 64,
        package_hash="b" * 64,
        game_type_contract_hash="c" * 64,
    )
    artifact_first = canonical_json_bytes(document_first)
    artifact_second = canonical_json_bytes(document_second)

    semantic_first = {
        name: document_first[name]
        for name in (
            "model_type",
            "feature_names",
            "imputation_values",
            "scaler_mean",
            "scaler_scale",
            "coefficients",
            "intercept",
            "probability_epsilon",
        )
    }
    semantic_second = {
        name: document_second[name]
        for name in (
            "model_type",
            "feature_names",
            "imputation_values",
            "scaler_mean",
            "scaler_scale",
            "coefficients",
            "intercept",
            "probability_epsilon",
        )
    }
    digests_first = DigestSet.for_json(document_first, semantic_document=semantic_first)
    digests_second = DigestSet.for_json(document_second, semantic_document=semantic_second)

    assert artifact_first == artifact_second
    assert digests_first.semantic_sha256 == digests_second.semantic_sha256
    assert digests_first.semantic_sha256 == sha256_hex(canonical_json_bytes(semantic_first))
    assert digests_first.canonical_sha256 == digests_second.canonical_sha256
    assert digests_first.canonical_sha256 == sha256_hex(artifact_first)
    assert digests_first.stored_sha256 == digests_second.stored_sha256
    assert digests_first.stored_sha256 == sha256_hex(artifact_first + b"\n")

    runtime_first = RuntimeModel.from_document(document_first)
    runtime_second = RuntimeModel.from_document(document_second)
    values = tuple(
        (first, None if math.isnan(second) else second) for first, second in refit_first.values
    )
    probabilities_first = tuple(runtime_first.predict_home_probability(row) for row in values)
    probabilities_second = tuple(runtime_second.predict_home_probability(row) for row in values)
    evaluation_first = evaluate(
        refit_first.game_pks, refit_first.labels, probabilities_first, baseline_first.probability
    )
    evaluation_second = evaluate(
        refit_second.game_pks,
        refit_second.labels,
        probabilities_second,
        baseline_second.probability,
    )

    assert probabilities_first == pytest.approx(probabilities_second, abs=REPRODUCIBILITY_TOLERANCE)
    assert (
        abs(evaluation_first.model_log_loss - evaluation_second.model_log_loss)
        <= REPRODUCIBILITY_TOLERANCE
    )
    assert (
        abs(evaluation_first.baseline_log_loss - evaluation_second.baseline_log_loss)
        <= REPRODUCIBILITY_TOLERANCE
    )
