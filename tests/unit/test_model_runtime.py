import math

import pytest

from mlb_predictor.modeling.artifact import ArtifactError, write_new_json
from mlb_predictor.modeling.runtime import load_runtime_model, model_document

_HASH = "b" * 64


def _document(*, coefficient: float, intercept: float, scale: float = 1.0) -> dict[str, object]:
    return model_document(
        feature_order=("rating",),
        imputation=(3.0,),
        mean=(0.0,),
        scale=(scale,),
        coefficients=(coefficient,),
        intercept=intercept,
        schema_hash=_HASH,
        package_hash=_HASH,
        refit_rowset_sha256=_HASH,
        game_type_contract_hash=_HASH,
    )


def test_runtime_uses_stable_sigmoid_for_extreme_scores(tmp_path) -> None:
    high_path = tmp_path / "high.json"
    low_path = tmp_path / "low.json"
    write_new_json(high_path, _document(coefficient=1.0, intercept=1_000.0))
    write_new_json(low_path, _document(coefficient=1.0, intercept=-1_000.0))

    assert load_runtime_model(high_path).predict_home_probability((0.0,)) == pytest.approx(
        1.0 - 1e-15
    )
    assert load_runtime_model(low_path).predict_home_probability((0.0,)) == pytest.approx(1e-15)


def test_runtime_imputes_missing_values_and_preserves_scale_one_path(tmp_path) -> None:
    path = tmp_path / "model.json"
    write_new_json(path, _document(coefficient=2.0, intercept=-1.0, scale=1.0))
    model = load_runtime_model(path)

    expected_missing = 1.0 / (1.0 + math.exp(-5.0))
    assert model.predict_home_probability({"rating": None}) == pytest.approx(expected_missing)
    assert model.predict_home_probability((3.0,)) == pytest.approx(expected_missing)


def test_runtime_rejects_feature_order_and_boolean_inputs(tmp_path) -> None:
    path = tmp_path / "model.json"
    write_new_json(path, _document(coefficient=1.0, intercept=0.0))
    model = load_runtime_model(path)

    with pytest.raises(ArtifactError, match="feature keys mismatch"):
        model.predict_home_probability({"other": 1.0})
    with pytest.raises(ArtifactError, match="feature order mismatch"):
        model.predict_home_probability(())
    with pytest.raises(ArtifactError, match="boolean feature"):
        model.predict_home_probability((True,))
