"""Dependency-light, fail-closed runtime for promoted canonical logistic JSON models."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from .artifact import ArtifactError, canonical_json_bytes, sha256_hex
from .evaluate import EPSILON, clipped_probability

MODEL_SCHEMA = "mlb-predictor.logistic-model/v1"
PROMOTED_SCHEMA = "mlb-predictor.promoted-bundle/v1"
MODEL_TYPE = "sklearn.linear_model.LogisticRegression"
GAME_TYPES = ("R", "F", "D", "L", "W")
_MAX_EXACT_JSON_INTEGER = 2**53 - 1
FEATURE_BUNDLE = "T"
_MODEL_KEYS = frozenset(
    {
        "schema_version",
        "model_type",
        "feature_names",
        "imputation_values",
        "scaler_mean",
        "scaler_scale",
        "coefficients",
        "intercept",
        "probability_epsilon",
        "game_types",
        "feature_bundle",
        "training_contract_sha256",
    }
)
_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "model_filename",
        "model_version",
        "model_semantic_sha256",
        "model_canonical_sha256",
        "model_stored_sha256",
        "model_stored_size",
        "source_commit",
        "package_version",
        "config_sha256",
        "feature_schema_sha256",
        "training_contract_sha256",
        "candidate_policy_sha256",
        "dataset_receipt_sha256",
        "candidate_lock_receipt_sha256",
        "selection_receipt_sha256",
        "holdout_open_receipt_sha256",
        "evaluation_receipt_sha256",
        "parity_receipt_sha256",
    }
)
_SEMANTIC_MODEL_KEYS = (
    "model_type",
    "feature_names",
    "imputation_values",
    "scaler_mean",
    "scaler_scale",
    "coefficients",
    "intercept",
    "probability_epsilon",
)
_RECEIPT_FIELDS = (
    "dataset_receipt_sha256",
    "candidate_lock_receipt_sha256",
    "selection_receipt_sha256",
    "holdout_open_receipt_sha256",
    "evaluation_receipt_sha256",
    "parity_receipt_sha256",
)


@dataclass(frozen=True)
class RuntimeModel:
    feature_names: tuple[str, ...]
    imputation_values: tuple[float, ...]
    scaler_mean: tuple[float, ...]
    scaler_scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    probability_epsilon: float
    training_contract_sha256: str

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> RuntimeModel:
        return PromotedBundle.parse_model_document(document)

    def predict_home_probability(
        self, values: Mapping[str, float | None] | Sequence[float | None]
    ) -> float:
        vector = _ordered_values(values, self.feature_names)
        score = self.intercept
        for value, imputation, mean, scale, coefficient in zip(
            vector,
            self.imputation_values,
            self.scaler_mean,
            self.scaler_scale,
            self.coefficients,
            strict=True,
        ):
            raw = imputation if value is None or math.isnan(value) else value
            score += coefficient * ((raw - mean) / scale)
        return clipped_probability(_stable_sigmoid(score), epsilon=self.probability_epsilon)


@dataclass(frozen=True)
class PromotedBundle:
    """A validated model/manifest pair whose byte bindings are all explicit."""

    model: RuntimeModel
    model_document: Mapping[str, Any]
    manifest: Mapping[str, Any]
    model_version: str

    @classmethod
    def build(
        cls,
        model_document: Mapping[str, Any],
        *,
        source_commit: str,
        package_version: str,
        config_sha256: str,
        feature_schema_sha256: str,
        candidate_policy_sha256: str,
        dataset_receipt_sha256: str,
        candidate_lock_receipt_sha256: str,
        selection_receipt_sha256: str,
        holdout_open_receipt_sha256: str,
        evaluation_receipt_sha256: str,
        parity_receipt_sha256: str,
    ) -> PromotedBundle:
        model = cls.parse_model_document(model_document)
        model_copy = dict(model_document)
        semantic = _model_semantic_sha256(model_copy)
        canonical_bytes = canonical_json_bytes(model_copy)
        stored_bytes = canonical_bytes + b"\n"
        manifest: dict[str, Any] = {
            "schema_version": PROMOTED_SCHEMA,
            "model_filename": "model.json",
            "model_version": f"sha256:{semantic}",
            "model_semantic_sha256": semantic,
            "model_canonical_sha256": sha256_hex(canonical_bytes),
            "model_stored_sha256": sha256_hex(stored_bytes),
            "model_stored_size": len(stored_bytes),
            "source_commit": _commit(source_commit),
            "package_version": _nonempty_string(package_version, "package_version"),
            "config_sha256": _hex(config_sha256, "config_sha256"),
            "feature_schema_sha256": _hex(feature_schema_sha256, "feature_schema_sha256"),
            "training_contract_sha256": model.training_contract_sha256,
            "candidate_policy_sha256": _hex(candidate_policy_sha256, "candidate_policy_sha256"),
            "dataset_receipt_sha256": _hex(dataset_receipt_sha256, "dataset_receipt_sha256"),
            "candidate_lock_receipt_sha256": _hex(
                candidate_lock_receipt_sha256, "candidate_lock_receipt_sha256"
            ),
            "selection_receipt_sha256": _hex(selection_receipt_sha256, "selection_receipt_sha256"),
            "holdout_open_receipt_sha256": _hex(
                holdout_open_receipt_sha256, "holdout_open_receipt_sha256"
            ),
            "evaluation_receipt_sha256": _hex(
                evaluation_receipt_sha256, "evaluation_receipt_sha256"
            ),
            "parity_receipt_sha256": _hex(parity_receipt_sha256, "parity_receipt_sha256"),
        }
        return cls(model, model_copy, manifest, manifest["model_version"])

    @classmethod
    def from_documents(
        cls, model_document: Mapping[str, Any], manifest: Mapping[str, Any]
    ) -> PromotedBundle:
        model = cls.parse_model_document(model_document)
        if set(manifest) != _MANIFEST_KEYS or manifest.get("schema_version") != PROMOTED_SCHEMA:
            raise ArtifactError("promoted manifest schema keys mismatch")
        if manifest["model_filename"] != "model.json":
            raise ArtifactError("promoted manifest model filename mismatch")
        semantic = _model_semantic_sha256(model_document)
        canonical_bytes = canonical_json_bytes(dict(model_document))
        stored_bytes = canonical_bytes + b"\n"
        expected = {
            "model_semantic_sha256": semantic,
            "model_canonical_sha256": sha256_hex(canonical_bytes),
            "model_stored_sha256": sha256_hex(stored_bytes),
            "model_stored_size": len(stored_bytes),
            "model_version": f"sha256:{semantic}",
            "training_contract_sha256": model.training_contract_sha256,
        }
        for name, value in expected.items():
            if manifest[name] != value:
                raise ArtifactError("promoted manifest model binding mismatch")
        for name in (
            "model_semantic_sha256",
            "model_canonical_sha256",
            "model_stored_sha256",
            "config_sha256",
            "feature_schema_sha256",
            "training_contract_sha256",
            "candidate_policy_sha256",
            *_RECEIPT_FIELDS,
        ):
            _hex(manifest[name], name)
        _stored_size(manifest["model_stored_size"])
        _commit(manifest["source_commit"])
        _nonempty_string(manifest["package_version"], "package_version")
        return cls(
            model,
            dict(model_document),
            dict(manifest),
            _nonempty_string(expected["model_version"], "model_version"),
        )

    @classmethod
    def from_bytes(cls, model_bytes: bytes, manifest_bytes: bytes) -> PromotedBundle:
        return cls.from_documents(
            _canonical_document_from_bytes(model_bytes, "model"),
            _canonical_document_from_bytes(manifest_bytes, "manifest"),
        )

    @classmethod
    def from_paths(cls, model_path: str | Path, manifest_path: str | Path) -> PromotedBundle:
        try:
            model_bytes = Path(model_path).read_bytes()
            manifest_bytes = Path(manifest_path).read_bytes()
        except OSError as error:
            raise ArtifactError("unreadable promoted bundle") from error
        return cls.from_bytes(model_bytes, manifest_bytes)

    @classmethod
    def load(cls, root: str | Path) -> PromotedBundle:
        root_path = Path(root)
        return cls.from_paths(root_path / "model.json", root_path / "manifest.json")

    @staticmethod
    def parse_model_document(document: Mapping[str, Any]) -> RuntimeModel:
        if set(document) != _MODEL_KEYS or document.get("schema_version") != MODEL_SCHEMA:
            raise ArtifactError("model schema keys mismatch")
        if document["model_type"] != MODEL_TYPE:
            raise ArtifactError("unsupported model type")
        if document["feature_bundle"] != FEATURE_BUNDLE:
            raise ArtifactError("model feature_bundle must be exactly T")
        if _string_tuple(document["game_types"], "game_types") != GAME_TYPES:
            raise ArtifactError("model game_types must be exactly R,F,D,L,W in order")
        names = _string_tuple(document["feature_names"], "feature_names")
        vectors = [
            _float_tuple(document[key], key)
            for key in ("imputation_values", "scaler_mean", "scaler_scale", "coefficients")
        ]
        imputation, mean, scale, coefficients = vectors
        width = len(names)
        if width == 0 or any(len(vector) != width for vector in vectors):
            raise ArtifactError("model feature vector width mismatch")
        if len(set(names)) != width or any(not name for name in names):
            raise ArtifactError("model feature names invalid")
        if any(value <= 0.0 for value in scale):
            raise ArtifactError("model scaler_scale must be positive")
        epsilon = _finite_float(document["probability_epsilon"], "probability_epsilon")
        if not 0.0 < epsilon < 0.5:
            raise ArtifactError("model probability_epsilon invalid")
        return RuntimeModel(
            names,
            imputation,
            mean,
            scale,
            coefficients,
            _finite_float(document["intercept"], "intercept"),
            epsilon,
            _hex(document["training_contract_sha256"], "training_contract_sha256"),
        )


def load_runtime_model(path: str | Path) -> RuntimeModel:
    """Load a standalone canonical model artifact without manifest fallback."""
    return PromotedBundle.parse_model_document(_canonical_document_from_path(path, "model"))


def load_promoted_bundle(path: str | Path) -> PromotedBundle:
    """Load exactly ``model.json`` and ``manifest.json`` from a promoted directory."""
    return PromotedBundle.load(path)


def model_document(
    *,
    feature_names: Sequence[str],
    imputation_values: Sequence[float],
    scaler_mean: Sequence[float],
    scaler_scale: Sequence[float],
    coefficients: Sequence[float],
    intercept: float,
    training_contract_sha256: str,
    probability_epsilon: float = EPSILON,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA,
        "model_type": MODEL_TYPE,
        "feature_names": list(feature_names),
        "imputation_values": [
            _producer_float(value, "imputation_values") for value in imputation_values
        ],
        "scaler_mean": [_producer_float(value, "scaler_mean") for value in scaler_mean],
        "scaler_scale": [_producer_float(value, "scaler_scale") for value in scaler_scale],
        "coefficients": [_producer_float(value, "coefficients") for value in coefficients],
        "intercept": _producer_float(intercept, "intercept"),
        "probability_epsilon": _producer_float(probability_epsilon, "probability_epsilon"),
        "game_types": list(GAME_TYPES),
        "feature_bundle": FEATURE_BUNDLE,
        "training_contract_sha256": training_contract_sha256,
    }
    PromotedBundle.parse_model_document(document)
    return document


def model_semantic_sha256(document: Mapping[str, Any]) -> str:
    """Return the validated predictive semantic identity for an exact model document."""
    PromotedBundle.parse_model_document(document)
    return _model_semantic_sha256(document)


def _model_semantic_sha256(document: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json_bytes({name: document[name] for name in _SEMANTIC_MODEL_KEYS}))


def _canonical_document_from_path(path: str | Path, name: str) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise ArtifactError(f"unreadable {name} artifact") from error
    return _canonical_document_from_bytes(raw, name)


def _canonical_document_from_bytes(raw: bytes, name: str) -> dict[str, Any]:
    try:
        document = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"unreadable {name} artifact") from error
    if not isinstance(document, dict):
        raise ArtifactError(f"{name} artifact root must be an object")
    if raw != canonical_json_bytes(document) + b"\n":
        raise ArtifactError(f"{name} artifact is not canonical JSON with one final LF")
    return document


def _stable_sigmoid(value: float) -> float:
    if not math.isfinite(value):
        raise ArtifactError("non-finite model score")
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _ordered_values(
    values: Mapping[str, float | None] | Sequence[float | None], order: Sequence[str]
) -> tuple[float | None, ...]:
    if isinstance(values, Mapping):
        if set(values) != set(order):
            raise ArtifactError("runtime feature keys mismatch")
        source = tuple(values[name] for name in order)
    else:
        source = tuple(values)
        if len(source) != len(order):
            raise ArtifactError("runtime feature order mismatch")
    result: list[float | None] = []
    for value in source:
        if value is None:
            result.append(None)
        elif isinstance(value, bool):
            raise ArtifactError("runtime boolean feature invalid")
        else:
            result.append(_runtime_float(value))
    return tuple(result)


def _finite_float(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ArtifactError(f"{name} must be a finite JSON number")
    if type(value) is int and abs(value) > _MAX_EXACT_JSON_INTEGER:
        raise ArtifactError(f"{name} integer exceeds exact JSON float range")
    try:
        result = float(value)
    except OverflowError as error:
        raise ArtifactError(f"{name} must be a finite JSON number") from error
    if not math.isfinite(result):
        raise ArtifactError(f"{name} must be a finite JSON number")
    return result


def _producer_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ArtifactError(f"{name} must be a finite numeric value")
    if isinstance(value, Integral) and abs(int(value)) > _MAX_EXACT_JSON_INTEGER:
        raise ArtifactError(f"{name} integer exceeds exact JSON float range")
    result = float(value)
    if not math.isfinite(result):
        raise ArtifactError(f"{name} must be a finite numeric value")
    return result


def _runtime_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ArtifactError("runtime feature must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ArtifactError("runtime feature must be numeric") from error
    if math.isinf(result):
        raise ArtifactError("runtime feature must not be infinite")
    return result


def _float_tuple(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ArtifactError(f"{name} must be an array")
    return tuple(_finite_float(item, name) for item in value)


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ArtifactError(f"{name} must be a string array")
    return tuple(value)


def _hex(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ArtifactError(f"invalid {name}")
    return value


def _commit(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ArtifactError("invalid source_commit")
    return value


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ArtifactError(f"invalid {name}")
    return value


def _stored_size(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ArtifactError("invalid model_stored_size")
    return value
