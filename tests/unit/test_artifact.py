import math

import pytest

from mlb_predictor.modeling.artifact import (
    ArtifactError,
    canonical_hash,
    canonical_json_bytes,
    read_json,
    write_new_json,
)
from mlb_predictor.modeling.runtime import RuntimeModel, model_document

_HASH = "a" * 64


def _model_document() -> dict[str, object]:
    return model_document(
        feature_order=("rating",),
        imputation=(0.0,),
        mean=(0.0,),
        scale=(1.0,),
        coefficients=(1.0,),
        intercept=0.0,
        schema_hash=_HASH,
        package_hash=_HASH,
        refit_rowset_sha256=_HASH,
        game_type_contract_hash=_HASH,
    )


def test_canonical_json_is_finite_sorted_and_round_trips_as_an_artifact(tmp_path) -> None:
    value = {"z": [1.5, "é"], "a": {"b": True}}
    expected = b'{"a":{"b":true},"z":[1.5,"\xc3\xa9"]}'

    assert canonical_json_bytes(value) == expected
    path = tmp_path / "artifact.json"
    assert write_new_json(path, value) == canonical_hash(value)
    assert read_json(path) == value

    with pytest.raises(ArtifactError, match="immutable artifact"):
        write_new_json(path, value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_canonical_json_rejects_nonfinite_values(value: float) -> None:
    with pytest.raises(ArtifactError, match="non-finite"):
        canonical_json_bytes({"value": value})


def test_read_json_fails_closed_on_noncanonical_order_and_nonfinite_json(tmp_path) -> None:
    ordered_wrong = tmp_path / "wrong-order.json"
    ordered_wrong.write_bytes(b'{"z":1,"a":2}\n')
    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_bytes(b'{"value":NaN}\n')

    with pytest.raises(ArtifactError, match="not canonical"):
        read_json(ordered_wrong)
    with pytest.raises(ArtifactError, match="non-finite"):
        read_json(nonfinite)


def test_runtime_model_fails_closed_on_schema_and_hash_corruption() -> None:
    document = _model_document()
    hash_corrupt = dict(document, model_sha256="0" * 64)

    with pytest.raises(ArtifactError, match="model hash mismatch"):
        RuntimeModel.from_document(hash_corrupt)

    schema_corrupt = dict(document, schema="mlb_predictor.logistic.v0")
    schema_corrupt["model_sha256"] = canonical_hash(
        {key: value for key, value in schema_corrupt.items() if key != "model_sha256"}
    )
    with pytest.raises(ArtifactError, match="unsupported model schema"):
        RuntimeModel.from_document(schema_corrupt)
