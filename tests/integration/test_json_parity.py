import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mlb_predictor.modeling.artifact import ArtifactError
from mlb_predictor.modeling.evaluate import PARITY_TOLERANCE, parity_gate
from mlb_predictor.modeling.runtime import RuntimeModel
from mlb_predictor.modeling.train import (
    SEED,
    export_canonical_model,
    fit_final_model,
    make_refit_rows,
)

_HASH = "c" * 64
_FEATURES = ("home_strength", "rest_days")


def _synthetic_rows() -> list[dict[str, object]]:
    labels = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
    return [
        {
            "game_pk": 1_000 + index,
            "season": 2024,
            "eligible": True,
            "label": label,
            "values": (
                float(index % 4) - 1.5,
                float("nan") if index == 3 else float((index * 3) % 5) - 2.0,
            ),
        }
        for index, label in enumerate(labels)
    ]


def test_canonical_runtime_json_matches_sklearn_probabilities_on_synthetic_rows() -> None:
    refit_rows = make_refit_rows(_synthetic_rows(), window=3, feature_order=_FEATURES)
    fitted = fit_final_model(refit_rows, _FEATURES)
    document = export_canonical_model(
        fitted,
        schema_hash=_HASH,
        package_hash=_HASH,
        game_type_contract_hash=_HASH,
    )
    runtime = RuntimeModel.from_document(document)

    raw_matrix = np.asarray(refit_rows.values, dtype=np.float64)
    imputation = np.array(
        [np.mean(column[np.isfinite(column)]) for column in raw_matrix.T], dtype=np.float64
    )
    imputed = np.where(np.isfinite(raw_matrix), raw_matrix, imputation)
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaled = scaler.fit_transform(imputed)
    reference_model = LogisticRegression(
        penalty="l2",
        dual=False,
        solver="liblinear",
        tol=1e-8,
        fit_intercept=True,
        intercept_scaling=1,
        class_weight=None,
        max_iter=2000,
        random_state=SEED,
    ).fit(scaled, np.asarray(refit_rows.labels, dtype=np.int64))

    prediction_rows = np.asarray(
        ((0.25, -0.5), (float("nan"), 1.5), (1.5, float("nan"))), dtype=np.float64
    )
    imputed_predictions = np.where(np.isfinite(prediction_rows), prediction_rows, imputation)
    reference = reference_model.predict_proba(scaler.transform(imputed_predictions))[:, 1]
    runtime_probabilities = tuple(
        runtime.predict_home_probability(tuple(row)) for row in prediction_rows
    )

    maximum_difference = max(
        abs(float(left) - right)
        for left, right in zip(reference, runtime_probabilities, strict=True)
    )
    assert maximum_difference <= PARITY_TOLERANCE
    assert parity_gate(reference, runtime_probabilities).accepted is True
    assert runtime_probabilities[1] == pytest.approx(float(reference[1]), abs=PARITY_TOLERANCE)
    with pytest.raises(ArtifactError, match="infinite"):
        runtime.predict_home_probability((float("inf"), 1.5))
