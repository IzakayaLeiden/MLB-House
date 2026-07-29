import math

import pytest

from mlb_predictor.modeling.artifact import (
    ArtifactError,
    canonical_json_bytes,
    sha256_hex,
    write_new_json,
)
from mlb_predictor.modeling.runtime import (
    FEATURE_BUNDLE,
    GAME_TYPES,
    PromotedBundle,
    load_promoted_bundle,
    load_runtime_model,
    model_document,
)

_HASH = "b" * 64


def _document(*, coefficient: float, intercept: float, scale: float = 1.0) -> dict[str, object]:
    return model_document(
        feature_names=("rating",),
        imputation_values=(3.0,),
        scaler_mean=(0.0,),
        scaler_scale=(scale,),
        coefficients=(coefficient,),
        intercept=intercept,
        training_contract_sha256=_HASH,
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


def _build(document: dict[str, object]) -> PromotedBundle:
    return PromotedBundle.build(
        document,
        source_commit="a" * 40,
        package_version="0.1.0",
        config_sha256=_HASH,
        feature_schema_sha256=_HASH,
        candidate_policy_sha256=_HASH,
        dataset_receipt_sha256=_HASH,
        candidate_lock_receipt_sha256=_HASH,
        selection_receipt_sha256=_HASH,
        holdout_open_receipt_sha256=_HASH,
        evaluation_receipt_sha256=_HASH,
        parity_receipt_sha256=_HASH,
    )


def _predictive_semantics(document: dict[str, object]) -> dict[str, object]:
    return {
        name: document[name]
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


def test_promoted_bundle_builder_binds_canonical_and_stored_bytes(tmp_path) -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    bundle = _build(document)
    promoted = tmp_path / "promoted"
    write_new_json(promoted / "model.json", document)
    write_new_json(promoted / "manifest.json", bundle.manifest)

    loaded = load_promoted_bundle(promoted)

    assert document["feature_bundle"] == FEATURE_BUNDLE == "T"
    assert document["game_types"] == list(GAME_TYPES) == ["R", "F", "D", "L", "W"]
    semantic_bytes = canonical_json_bytes(_predictive_semantics(document))
    canonical_bytes = canonical_json_bytes(document)
    stored_bytes = canonical_bytes + b"\n"
    assert loaded.model_version == f"sha256:{sha256_hex(semantic_bytes)}"
    assert loaded.manifest["model_semantic_sha256"] == sha256_hex(semantic_bytes)
    assert loaded.manifest["model_canonical_sha256"] == sha256_hex(canonical_bytes)
    assert loaded.manifest["model_stored_sha256"] == sha256_hex(stored_bytes)
    assert loaded.manifest["model_stored_size"] == len(stored_bytes)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("feature_bundle", "TEAM"),
        ("feature_bundle", None),
        ("game_types", ["R"]),
        ("game_types", ["F", "R", "D", "L", "W"]),
    ],
)
def test_model_parser_rejects_alias_missing_and_reordered_abi(field: str, value: object) -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    if value is None or (field == "game_types" and value == ["R"]):
        document.pop(field)
    else:
        document[field] = value

    with pytest.raises(ArtifactError):
        PromotedBundle.parse_model_document(document)


def test_promoted_bundle_rejects_noncanonical_and_corrupt_model_before_scoring() -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    bundle = _build(document)
    model_bytes = canonical_json_bytes(document) + b"\n"
    manifest_bytes = canonical_json_bytes(bundle.manifest) + b"\n"

    with pytest.raises(ArtifactError, match="canonical JSON"):
        PromotedBundle.from_bytes(model_bytes[:-1], manifest_bytes)
    corrupt = bytearray(model_bytes)
    corrupt[0] = ord("[")
    with pytest.raises(ArtifactError):
        PromotedBundle.from_bytes(bytes(corrupt), manifest_bytes)
    semantic_corruption = {**document, "intercept": 2.0}
    with pytest.raises(ArtifactError, match="binding mismatch"):
        PromotedBundle.from_bytes(canonical_json_bytes(semantic_corruption) + b"\n", manifest_bytes)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("intercept", True),
        ("intercept", "0.0"),
        ("coefficients", [True]),
        ("coefficients", ["1.0"]),
        ("intercept", float("nan")),
        ("intercept", float("inf")),
    ],
)
def test_model_parser_rejects_non_json_numeric_values(field: str, value: object) -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    document[field] = value

    with pytest.raises(ArtifactError):
        PromotedBundle.parse_model_document(document)


def test_model_parser_rejects_oversized_json_integer() -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    document["intercept"] = 10**1000

    with pytest.raises(ArtifactError, match="exact JSON float range"):
        PromotedBundle.parse_model_document(document)


@pytest.mark.parametrize("value", (2**53, -(2**53)))
def test_model_parser_rejects_json_integers_outside_exact_float_range(value: int) -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    document["intercept"] = value

    with pytest.raises(ArtifactError, match="exact JSON float range"):
        PromotedBundle.parse_model_document(document)


def test_model_document_rejects_lossy_integer_conversion_at_exact_float_boundary() -> None:
    with pytest.raises(ArtifactError, match="exact JSON float range"):
        model_document(
            feature_names=("rating",),
            imputation_values=(0.0,),
            scaler_mean=(0.0,),
            scaler_scale=(1.0,),
            coefficients=(1.0,),
            intercept=2**53,
            training_contract_sha256=_HASH,
        )


@pytest.mark.parametrize("loader", ("bytes", "paths"))
@pytest.mark.parametrize(
    "field",
    (
        "model_version",
        "model_semantic_sha256",
        "model_canonical_sha256",
        "model_stored_sha256",
        "model_stored_size",
        "training_contract_sha256",
    ),
)
def test_promoted_bundle_rejects_each_independently_mutated_manifest_binding(
    tmp_path, loader: str, field: str
) -> None:
    document = _document(coefficient=1.0, intercept=0.0)
    manifest = dict(_build(document).manifest)
    if field == "model_stored_size":
        manifest[field] += 1
    elif field == "model_version":
        manifest[field] = f"sha256:{'0' * 64}"
    else:
        manifest[field] = "0" * 64
    model_bytes = canonical_json_bytes(document) + b"\n"
    manifest_bytes = canonical_json_bytes(manifest) + b"\n"

    with pytest.raises(ArtifactError, match="binding mismatch"):
        if loader == "bytes":
            PromotedBundle.from_bytes(model_bytes, manifest_bytes)
        else:
            model_path = tmp_path / "model.json"
            manifest_path = tmp_path / "manifest.json"
            model_path.write_bytes(model_bytes)
            manifest_path.write_bytes(manifest_bytes)
            PromotedBundle.from_paths(model_path, manifest_path)
