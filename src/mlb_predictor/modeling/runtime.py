"""Dependency-light, fail-closed runtime for canonical logistic JSON models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from .artifact import ArtifactError, canonical_hash, read_json
from .evaluate import EPSILON, clipped_probability

MODEL_SCHEMA = "mlb_predictor.logistic.v1"


@dataclass(frozen=True)
class RuntimeModel:
    feature_order: tuple[str, ...]
    imputation: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    epsilon: float
    schema_hash: str
    package_hash: str
    refit_rowset_sha256: str
    game_type_contract_hash: str

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> RuntimeModel:
        required = {
            "coefficients",
            "epsilon",
            "feature_order",
            "game_type_contract_hash",
            "imputation",
            "intercept",
            "mean",
            "model_sha256",
            "package_hash",
            "refit_rowset_sha256",
            "scale",
            "schema",
            "schema_hash",
        }
        if set(document) != required:
            raise ArtifactError("model schema keys mismatch")
        if document["schema"] != MODEL_SCHEMA:
            raise ArtifactError("unsupported model schema")
        body = dict(document)
        model_hash = body.pop("model_sha256")
        if not isinstance(model_hash, str) or canonical_hash(body) != model_hash:
            raise ArtifactError("model hash mismatch")
        order = _string_tuple(document["feature_order"], "feature_order")
        vectors = [
            _float_tuple(document[key], key)
            for key in ("imputation", "mean", "scale", "coefficients")
        ]
        imputation, mean, scale, coefficients = vectors
        width = len(order)
        if width == 0 or any(len(vector) != width for vector in vectors):
            raise ArtifactError("model feature vector width mismatch")
        if len(set(order)) != width or any(not name for name in order):
            raise ArtifactError("model feature order invalid")
        if any(value <= 0.0 for value in scale):
            raise ArtifactError("model scale must be positive")
        epsilon = _finite_float(document["epsilon"], "epsilon")
        if not 0.0 < epsilon < 0.5:
            raise ArtifactError("model epsilon invalid")
        return cls(
            order,
            imputation,
            mean,
            scale,
            coefficients,
            _finite_float(document["intercept"], "intercept"),
            epsilon,
            _hex(document["schema_hash"], "schema_hash"),
            _hex(document["package_hash"], "package_hash"),
            _hex(document["refit_rowset_sha256"], "refit_rowset_sha256"),
            _hex(document["game_type_contract_hash"], "game_type_contract_hash"),
        )

    def predict_home_probability(
        self, values: Mapping[str, float | None] | Sequence[float | None]
    ) -> float:
        vector = _ordered_values(values, self.feature_order)
        score = self.intercept
        for value, imputation, mean, scale, coefficient in zip(
            vector, self.imputation, self.mean, self.scale, self.coefficients, strict=True
        ):
            raw = imputation if value is None or math.isnan(value) else value
            score += coefficient * ((raw - mean) / scale)
        return clipped_probability(_stable_sigmoid(score), epsilon=self.epsilon)


def load_runtime_model(path: str | Path) -> RuntimeModel:
    return RuntimeModel.from_document(read_json(path))


def model_document(
    *,
    feature_order: Sequence[str],
    imputation: Sequence[float],
    mean: Sequence[float],
    scale: Sequence[float],
    coefficients: Sequence[float],
    intercept: float,
    schema_hash: str,
    package_hash: str,
    refit_rowset_sha256: str,
    game_type_contract_hash: str,
    epsilon: float = EPSILON,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "coefficients": list(coefficients),
        "epsilon": float(epsilon),
        "feature_order": list(feature_order),
        "game_type_contract_hash": game_type_contract_hash,
        "imputation": list(imputation),
        "intercept": float(intercept),
        "mean": list(mean),
        "package_hash": package_hash,
        "refit_rowset_sha256": refit_rowset_sha256,
        "scale": list(scale),
        "schema": MODEL_SCHEMA,
        "schema_hash": schema_hash,
    }
    # Validate before hashing, including finite values and exact structural keys.
    provisional = dict(body, model_sha256="0" * 64)
    RuntimeModel.from_document({**provisional, "model_sha256": canonical_hash(body)})
    body["model_sha256"] = canonical_hash(body)
    return body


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
    if isinstance(value, bool):
        raise ArtifactError(f"{name} must be a finite float")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"{name} must be a finite float") from error
    if not math.isfinite(result):
        raise ArtifactError(f"{name} must be a finite float")
    return result


def _runtime_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ArtifactError("runtime boolean feature invalid")
    if not isinstance(value, Real):
        raise ArtifactError("runtime feature must be numeric")
    result = float(value)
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
