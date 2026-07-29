"""Deterministic final fitting for the sealed logistic-regression candidate."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TypeGuard

import numpy as np
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from .artifact import ArtifactError, canonical_json_bytes
from .splits import final_refit_bounds

SEED = 20260724


@dataclass(frozen=True)
class RefitRows:
    game_pks: tuple[int, ...]
    labels: tuple[int, ...]
    values: tuple[tuple[float, ...], ...]
    rowset_sha256: str
    label_sha256: str

    @property
    def row_count(self) -> int:
        return len(self.game_pks)


@dataclass(frozen=True)
class FittedLogisticModel:
    feature_order: tuple[str, ...]
    imputation: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    baseline_probability: float
    refit_rows: RefitRows


def make_refit_rows(
    rows: Iterable[object], *, window: int, feature_order: Sequence[str]
) -> RefitRows:
    """Select exactly the eligible final rows in stable gamePk order.

    Rows may be mappings or objects with game_pk/gamePk, season, label and values
    attributes. Required-lineage eligibility is deliberately explicit: a false
    ``eligible`` value excludes a row; optional missing feature values remain and
    are imputed rather than deleting the row.
    """
    lower, upper = final_refit_bounds(window)
    selected: list[tuple[int, int, tuple[float, ...]]] = []
    width = len(feature_order)
    for row in rows:
        season = _field(row, "season")
        if not isinstance(season, int) or not lower <= season <= upper:
            continue
        if _field(row, "eligible", True) is not True:
            continue
        game_pk = _field(row, "game_pk", _field(row, "gamePk"))
        label = _field(row, "label")
        values = _field(row, "values")
        if not isinstance(game_pk, int) or not isinstance(label, int) or label not in (0, 1):
            raise ArtifactError("invalid refit row identity or label")
        if not _is_iterable_of_objects(values):
            raise ArtifactError("invalid refit feature values")
        try:
            vector = tuple(float(value) for value in values)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise ArtifactError("invalid refit feature values") from error
        if len(vector) != width:
            raise ArtifactError("refit feature width mismatch")
        selected.append((game_pk, label, vector))
    selected.sort(key=lambda value: value[0])
    if not selected or len({item[0] for item in selected}) != len(selected):
        raise ArtifactError("refit rows must be nonempty and unique by gamePk")
    game_pks = tuple(item[0] for item in selected)
    labels = tuple(item[1] for item in selected)
    values = tuple(item[2] for item in selected)
    return RefitRows(game_pks, labels, values, _rowset_hash(game_pks), _label_hash(labels))


def fit_final_model(rows: RefitRows, feature_order: Sequence[str]) -> FittedLogisticModel:
    if rows.row_count < 2 or len(set(rows.labels)) != 2:
        raise ArtifactError("final fitting requires both label classes")
    matrix = np.asarray(rows.values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_order):
        raise ArtifactError("refit matrix shape mismatch")
    imputation = _imputation_values(matrix)
    imputed = _impute(matrix, imputation)
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaled = scaler.fit_transform(imputed)
    model = LogisticRegression(
        penalty="l2",
        dual=False,
        solver="liblinear",
        tol=1e-8,
        fit_intercept=True,
        intercept_scaling=1,
        class_weight=None,
        max_iter=2000,
        random_state=SEED,
    )
    model.fit(scaled, np.asarray(rows.labels, dtype=np.int64))
    scales = np.asarray(scaler.scale_, dtype=np.float64)
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ArtifactError("invalid fitted scaler")
    return FittedLogisticModel(
        tuple(feature_order),
        tuple(float(value) for value in imputation),
        tuple(float(value) for value in scaler.mean_),
        tuple(float(value) for value in scales),
        tuple(float(value) for value in model.coef_[0]),
        float(model.intercept_[0]),
        float(np.mean(rows.labels)),
        rows,
    )


def _field(row: object, name: str, default: object = None) -> object:
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _is_iterable_of_objects(value: object) -> TypeGuard[Iterable[object]]:
    return isinstance(value, Iterable)


def _imputation_values(matrix: np.ndarray) -> np.ndarray:
    result = np.empty(matrix.shape[1], dtype=np.float64)
    for column in range(matrix.shape[1]):
        finite = matrix[:, column][np.isfinite(matrix[:, column])]
        # Feature construction owns fixed defaults. A completely absent optional
        # column has a deterministic neutral fallback rather than a dropped row.
        result[column] = float(np.mean(finite)) if finite.size else 0.0
    return result


def _impute(matrix: np.ndarray, values: np.ndarray) -> np.ndarray:
    result = np.array(matrix, dtype=np.float64, copy=True)
    invalid = ~np.isfinite(result)
    if invalid.any():
        result[invalid] = np.broadcast_to(values, result.shape)[invalid]
    return result


def export_canonical_model(
    model: FittedLogisticModel,
    *,
    schema_hash: str,
    package_hash: str,
    game_type_contract_hash: str,
) -> dict[str, object]:
    """Return the runtime JSON document for this exact final fit."""
    from .runtime import model_document

    training_contract_sha256 = sha256(
        canonical_json_bytes(
            {
                "feature_names": list(model.feature_order),
                "schema_sha256": schema_hash,
                "package_sha256": package_hash,
                "refit_rowset_sha256": model.refit_rows.rowset_sha256,
                "game_type_contract_sha256": game_type_contract_hash,
            }
        )
    ).hexdigest()
    return model_document(
        feature_names=model.feature_order,
        imputation_values=model.imputation,
        scaler_mean=model.mean,
        scaler_scale=model.scale,
        coefficients=model.coefficients,
        intercept=model.intercept,
        training_contract_sha256=training_contract_sha256,
    )


def _rowset_hash(game_pks: Sequence[int]) -> str:
    return sha256(canonical_json_bytes(list(game_pks))).hexdigest()


def _label_hash(labels: Sequence[int]) -> str:
    return sha256(canonical_json_bytes(list(labels))).hexdigest()
