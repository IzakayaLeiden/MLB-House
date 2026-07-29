"""Offline, file-backed training lifecycle rooted at an artifact directory."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..data.collector import AppendOnlyObservationStore
from ..data.historical import HistoricalScheduleIngestor
from ..features.historical import build_historical_team_rows
from ..mlb.client import MlbClientError, MlbStatsClient
from .artifact import (
    ArtifactError,
    Receipt,
    artifact_sha256,
    canonical_hash,
    read_bound_json,
    read_json,
    write_new_json,
)
from .baseline import HomeWinBaseline
from .candidates import TEAM_FEATURES, Candidate, enumerate_candidates, select_candidate
from .evaluate import (
    RELATIVE_GATE,
    REPRODUCIBILITY_TOLERANCE,
    evaluate,
    parity_gate,
    performance_gate,
    reproducibility_gate,
)
from .holdout import HoldoutCapability, Lifecycle
from .runtime import RuntimeModel, model_document
from .splits import final_refit_bounds, rolling_origin_folds


class _PredictionRow(TypedDict):
    game_pk: int
    values: tuple[float, ...]


HISTORICAL_SEASONS = tuple(range(2014, 2025))
HOLDOUT_SEASON = 2025


def paths(root: Path) -> dict[str, Path]:
    return {
        name: root / name
        for name in (
            "availability.json",
            "dataset.json",
            "candidates.json",
            "selection.json",
            "holdout-open.json",
            "holdout-acquisition-attempt.json",
            "holdout-acquired.json",
            "evaluation.json",
            "parity.json",
            "canonical-model.json",
            "promoted.json",
        )
    }


def audit(root: Path, output: Path) -> int:
    try:
        games = _fetch(HISTORICAL_SEASONS, root)
        _validate_games(games, HISTORICAL_SEASONS)
    except ValueError as error:
        reason = (
            "HISTORICAL_DUPLICATE_CONFLICT"
            if str(error).startswith("conflicting duplicate gamePk:")
            else "HISTORICAL_AVAILABILITY_OR_SCHEMA_FAILED"
        )
        return _terminal(output, "NO_GO", reason)
    except (MlbClientError, KeyError, OSError, TypeError):
        return _terminal(output, "NO_GO", "HISTORICAL_AVAILABILITY_OR_SCHEMA_FAILED")
    if any(game.completed_at is None for game in games):
        return _terminal(output, "NO_GO", "HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE")
    evidence = sorted({oid for game in games for oid in game.observation_ids})
    if not evidence:
        return _terminal(output, "NO_GO", "NO_APPEND_ONLY_EVIDENCE")
    _receipt(
        output,
        "AVAILABILITY_AUDITED",
        None,
        {
            "seasons": list(HISTORICAL_SEASONS),
            "game_count": len(games),
            "games_sha256": canonical_hash([game.as_dict() for game in games]),
            "evidence_ids": evidence,
            "evidence_sha256": canonical_hash(evidence),
            "game_type_contract": ["R", "F", "D", "L", "W"],
            "decision": "GO",
        },
    )
    return 0


def dataset(root: Path, output: Path, audit_path: Path) -> int:
    audited = _receipt_from(audit_path, "AVAILABILITY_AUDITED")
    games = _fetch(HISTORICAL_SEASONS, root)
    _validate_games(games, HISTORICAL_SEASONS)
    evidence = sorted({oid for game in games for oid in game.observation_ids})
    game_docs = [game.as_dict() for game in games]
    if (
        audited.payload.get("games_sha256") != canonical_hash(game_docs)
        or audited.payload.get("evidence_sha256") != canonical_hash(evidence)
        or audited.payload.get("evidence_ids") != evidence
        or audited.payload.get("game_count") != len(games)
    ):
        raise ArtifactError("dataset games do not match availability audit")
    rows = build_historical_team_rows(games)
    if len(rows) != len(games):
        raise ArtifactError("TEAM row coverage mismatch")
    row_docs = [row.as_dict() for row in rows]
    if any(not isinstance(row, Mapping) for row in row_docs):
        raise ArtifactError("TEAM rows are malformed")
    game_path, row_path = root / "canonical-games.json", root / "team-rows.json"
    write_new_json(game_path, {"games": game_docs, "sha256": canonical_hash(game_docs)})
    write_new_json(row_path, {"rows": row_docs, "sha256": canonical_hash(row_docs)})
    payload = {
        "audit_sha256": audited.sha256,
        "games_path": str(game_path),
        "rows_path": str(row_path),
        "games_sha256": canonical_hash(game_docs),
        "rows_sha256": canonical_hash(row_docs),
        "games_artifact_sha256": artifact_sha256(game_path),
        "rows_artifact_sha256": artifact_sha256(row_path),
        "schema_hash": canonical_hash(list(TEAM_FEATURES)),
        "game_count": len(games),
        "row_count": len(rows),
        "seasons": list(HISTORICAL_SEASONS),
        "zero_read_season": HOLDOUT_SEASON,
    }
    _receipt(output, "DATASET_BUILT", audited.sha256, payload)
    return 0


def seal(root: Path, output: Path, dataset_path: Path, config_sha256: str) -> int:
    built = _receipt_from(dataset_path, "DATASET_BUILT")
    candidates = enumerate_candidates(context_eligible=False, starter_eligible=False)
    if len(candidates) != 12:
        raise ArtifactError("TEAM candidate contract mismatch")
    lock = [candidate.as_lock_value() for candidate in candidates]
    _receipt(
        output,
        "CANDIDATES_SEALED",
        built.sha256,
        {
            "dataset_sha256": built.sha256,
            "dataset_rows_sha256": built.payload["rows_sha256"],
            "config_sha256": config_sha256,
            "candidates": lock,
            "candidates_sha256": canonical_hash(lock),
            "zero_read_season": HOLDOUT_SEASON,
        },
    )
    return 0


def select(root: Path, output: Path, lock_path: Path, dataset_path: Path) -> int:
    lock = _receipt_from(lock_path, "CANDIDATES_SEALED")
    built = _receipt_from(dataset_path, "DATASET_BUILT")
    if lock.predecessor_sha256 != built.sha256:
        raise ArtifactError("candidate lock does not chain to dataset")
    rows = _rows(built)
    candidates = tuple(_candidate(value) for value in lock.payload.get("candidates", []))
    if len(candidates) != 12 or any(c.bundle != "T" for c in candidates):
        raise ArtifactError("sealed candidate set is invalid")
    losses: list[tuple[Candidate, float]] = []
    for candidate in candidates:
        fold_losses = []
        for fold in rolling_origin_folds(candidate.window):
            train = [
                r for r in rows if fold.train_start_season <= r["season"] <= fold.train_end_season
            ]
            valid = [r for r in rows if r["season"] == fold.validation_season]
            probabilities, _ = _fit_predict(train, valid, candidate.c)
            fold_losses.append(
                evaluate(
                    _pks(valid), _labels(valid), probabilities, _baseline(train)
                ).model_log_loss
            )
        losses.append((candidate, float(np.mean(fold_losses))))
    chosen = select_candidate(losses)
    lower, upper = final_refit_bounds(chosen.window)
    final_rows = [r for r in rows if lower <= r["season"] <= upper]
    _, fitted = _fit_predict(final_rows, final_rows, chosen.c)
    model = _model(fitted, chosen, built)
    model_path = root / "preholdout-model.json"
    write_new_json(model_path, model)
    baseline = HomeWinBaseline.fit(_pks(final_rows), _labels(final_rows))
    selection = {
        "candidate": chosen.as_lock_value(),
        "losses": [{"id": c.candidate_id, "loss": loss} for c, loss in losses],
        "final_bounds": [lower, upper],
        "final_row_count": len(final_rows),
        "final_rowset_sha256": canonical_hash(_pks(final_rows)),
        "final_label_sha256": baseline.receipt.label_sha256,
        "baseline_probability": baseline.probability,
        "baseline_receipt": {
            "row_count": baseline.receipt.row_count,
            "rowset_sha256": baseline.receipt.rowset_sha256,
            "label_sha256": baseline.receipt.label_sha256,
        },
        "model_path": str(model_path),
        "model_sha256": model["model_sha256"],
        "model_artifact_sha256": artifact_sha256(model_path),
        "dataset_sha256": built.sha256,
        "artifact_root": str(root.resolve()),
        "authority_sha256": canonical_hash(
            {"artifact_root": str(root.resolve()), "dataset_sha256": built.sha256}
        ),
    }
    _receipt(output, "SELECTED", lock.sha256, selection)
    return 0


def open_holdout(output: Path, selection_path: Path) -> int:
    selected = _receipt_from(selection_path, "SELECTED")
    if (
        Path(str(selected.payload.get("artifact_root"))).resolve()
        != selection_path.parent.resolve()
    ):
        raise ArtifactError("holdout authority is bound to a different artifact root")
    opened, capability = Lifecycle.from_receipt(selected.document()).open_holdout(
        {
            "season": HOLDOUT_SEASON,
            "selection_sha256": selected.sha256,
            "authority_sha256": selected.payload.get("authority_sha256"),
        }
    )
    if capability.season != HOLDOUT_SEASON:
        raise ArtifactError("holdout capability mismatch")
    write_new_json(output, opened.receipt.document())
    return 0


def evaluate_holdout(
    root: Path, output: Path, opened_path: Path, selection_path: Path, dataset_path: Path
) -> int:
    opened = _receipt_from(opened_path, "HOLDOUT_OPENED")
    selected = _receipt_from(selection_path, "SELECTED")
    if opened.predecessor_sha256 != selected.sha256:
        raise ArtifactError("holdout receipt does not chain to selection")
    if selected.payload.get("artifact_root") != str(root.resolve()):
        raise ArtifactError("holdout authority is bound to a different artifact root")
    if selected.payload.get("authority_sha256") != canonical_hash(
        {
            "artifact_root": str(root.resolve()),
            "dataset_sha256": selected.payload.get("dataset_sha256"),
        }
    ):
        raise ArtifactError("holdout authority is invalid")
    built = _receipt_from(dataset_path, "DATASET_BUILT")
    if selected.payload.get("dataset_sha256") != built.sha256:
        raise ArtifactError("selected dataset does not match evaluation dataset")
    _require_sha256(selected.payload.get("model_sha256"), "selected model_sha256")
    _require_sha256(selected.payload.get("model_artifact_sha256"), "selected model_artifact_sha256")
    _rows(built)
    attempt_path = root / "holdout-acquisition-attempt.json"
    capability = HoldoutCapability(opened.sha256)
    attempt_lifecycle = Lifecycle.from_receipt(opened.document()).attempt_acquisition(
        capability,
        {
            "season": HOLDOUT_SEASON,
            "selection_sha256": selected.sha256,
            "dataset_sha256": built.sha256,
            "artifact_root": str(root.resolve()),
            "authority_sha256": selected.payload["authority_sha256"],
        },
    )
    write_new_json(attempt_path, attempt_lifecycle.receipt.document())
    attempt = _receipt_from(attempt_path, "HOLDOUT_ACQUISITION_ATTEMPTED")
    try:
        games = _fetch((HOLDOUT_SEASON,), root, capability)
    except MlbClientError:
        return _terminal(output, "REJECTED", "HOLDOUT_ACQUISITION_FAILED", attempt.sha256)
    game_docs = [game.as_dict() for game in games]
    acquisition_payload = {
        "season": HOLDOUT_SEASON,
        "row_count": len(games),
        "games_sha256": canonical_hash(game_docs),
        "evidence_sha256": canonical_hash(
            sorted({oid for game in games for oid in game.observation_ids})
        ),
        "selection_sha256": selected.sha256,
        "dataset_sha256": built.sha256,
        "model_sha256": selected.payload["model_sha256"],
        "artifact_root": str(root.resolve()),
        "authority_sha256": selected.payload["authority_sha256"],
    }
    acquired_lifecycle = Lifecycle.from_receipt(attempt.document()).record_acquisition(
        capability, acquisition_payload
    )
    write_new_json(root / "holdout-acquired.json", acquired_lifecycle.receipt.document())
    acquired = _receipt_from(root / "holdout-acquired.json", "HOLDOUT_ACQUIRED")
    try:
        _validate_games(games, (HOLDOUT_SEASON,))
        all_games = _load_games(root, built) + games
        holdout_rows = [
            row.as_dict()
            for row in build_historical_team_rows(all_games)
            if row.season == HOLDOUT_SEASON
        ]
        ordered_holdout_rows = _prediction_rows(holdout_rows)
        if len(ordered_holdout_rows) != len(games):
            raise ArtifactError("HOLDOUT_TEAM_ROW_COVERAGE_FAILED")
    except ArtifactError as error:
        return _terminal(
            output, "REJECTED", str(error), acquired.sha256, {"acquisition_sha256": acquired.sha256}
        )
    try:
        model = read_bound_json(
            selected.payload["model_path"], str(selected.payload["model_artifact_sha256"])
        )
        if model.get("model_sha256") != selected.payload.get("model_sha256"):
            raise ArtifactError("selected model does not match sealed model hash")
        _require_sha256(model.get("model_sha256"), "canonical model_sha256")
        runtime = RuntimeModel.from_document(model)
        final_rows = [
            row
            for row in _rows(built)
            if selected.payload["final_bounds"][0]
            <= row["season"]
            <= selected.payload["final_bounds"][1]
        ]
        if (
            canonical_hash(_pks(final_rows)) != selected.payload.get("final_rowset_sha256")
            or canonical_hash(_labels(final_rows)) != selected.payload.get("final_label_sha256")
            or len(final_rows) != selected.payload.get("final_row_count")
        ):
            raise ArtifactError("selected baseline rows do not match sealed selection")
        baseline = _baseline(final_rows)
        if baseline != selected.payload.get("baseline_probability"):
            raise ArtifactError("selected baseline does not match sealed selection")
        probabilities = [
            runtime.predict_home_probability(row["values"]) for row in ordered_holdout_rows
        ]
        first = evaluate(_pks(holdout_rows), _labels(holdout_rows), probabilities, baseline)
        chosen = _candidate(selected.payload["candidate"])
        _, again = _fit_predict(final_rows, final_rows, chosen.c)
        repeated = _model(again, chosen, built)
        repeated_runtime = RuntimeModel.from_document(repeated)
        second = evaluate(
            _pks(holdout_rows),
            _labels(holdout_rows),
            [
                repeated_runtime.predict_home_probability(row["values"])
                for row in ordered_holdout_rows
            ],
            baseline,
        )
        performance = performance_gate(first)
        _require_sha256(repeated.get("model_sha256"), "repeated model_sha256")
        reproducible = reproducibility_gate(
            first,
            second,
            first_model_sha256=model["model_sha256"],
            second_model_sha256=repeated["model_sha256"],
        )
    except ArtifactError as error:
        return _terminal(
            output, "REJECTED", str(error), acquired.sha256, {"acquisition_sha256": acquired.sha256}
        )
    if not performance.accepted or not reproducible.accepted:
        return _terminal(
            output,
            "REJECTED",
            performance.reason or reproducible.reason or "HOLDOUT_GATE_FAILED",
            acquired.sha256,
            {
                "model_log_loss": first.model_log_loss,
                "baseline_log_loss": first.baseline_log_loss,
                "performance_criterion": "model_log_loss <= baseline_log_loss * relative_threshold",
                "relative_threshold": RELATIVE_GATE,
                "reproducibility_delta": abs(first.model_log_loss - second.model_log_loss),
                "reproducibility_tolerance": REPRODUCIBILITY_TOLERANCE,
                "model_sha256": model["model_sha256"],
                "repeated_model_sha256": repeated["model_sha256"],
                "holdout_rowset_sha256": canonical_hash(_pks(holdout_rows)),
                "holdout_label_sha256": canonical_hash(_labels(holdout_rows)),
            },
        )
    canonical = root / "canonical-model.json"
    holdout_path = root / "holdout-team-rows.json"
    write_new_json(canonical, model)
    write_new_json(holdout_path, {"rows": holdout_rows, "sha256": canonical_hash(holdout_rows)})
    _receipt(
        output,
        "EVALUATED",
        acquired.sha256,
        {
            "evaluation": first.__dict__,
            "selection_sha256": selected.sha256,
            "dataset_sha256": built.sha256,
            "artifact_root": str(root.resolve()),
            "authority_sha256": selected.payload["authority_sha256"],
            "canonical_model_path": str(canonical),
            "model_sha256": model["model_sha256"],
            "canonical_model_artifact_sha256": artifact_sha256(canonical),
            "holdout_rows_path": str(holdout_path),
            "holdout_rows_sha256": canonical_hash(holdout_rows),
            "holdout_rows_artifact_sha256": artifact_sha256(holdout_path),
            "holdout_rowset_sha256": canonical_hash(_pks(holdout_rows)),
            "holdout_label_sha256": canonical_hash(_labels(holdout_rows)),
            "baseline_sha256": canonical_hash(
                {"probability": baseline, "rowset": _pks(final_rows), "labels": _labels(final_rows)}
            ),
            "reproducibility_delta": abs(first.model_log_loss - second.model_log_loss),
            "repeated_model_sha256": repeated["model_sha256"],
        },
    )
    return 0


def verify_parity(root: Path, output: Path, evaluation_path: Path) -> int:
    evaluated = _receipt_from(evaluation_path, "EVALUATED")
    _require_root_authority(evaluated, root, "evaluation")
    if (
        Path(str(evaluated.payload.get("canonical_model_path"))).resolve()
        != (root / "canonical-model.json").resolve()
    ):
        raise ArtifactError("canonical model is bound to a different artifact root")
    if (
        Path(str(evaluated.payload.get("holdout_rows_path"))).resolve()
        != (root / "holdout-team-rows.json").resolve()
    ):
        raise ArtifactError("holdout rows are bound to a different artifact root")
    _require_sha256(evaluated.payload.get("model_sha256"), "evaluation model_sha256")
    model_path = Path(str(evaluated.payload["canonical_model_path"]))
    model = read_bound_json(model_path, str(evaluated.payload["canonical_model_artifact_sha256"]))
    if model.get("model_sha256") != evaluated.payload.get("model_sha256"):
        raise ArtifactError("canonical model does not match evaluation receipt")
    runtime = RuntimeModel.from_document(model)
    rows_path = Path(str(evaluated.payload["holdout_rows_path"]))
    rows_document = read_bound_json(
        rows_path, str(evaluated.payload["holdout_rows_artifact_sha256"])
    )
    rows = _holdout_rows_document(rows_document, str(evaluated.payload["holdout_rows_sha256"]))
    if canonical_hash(tuple(row["game_pk"] for row in rows)) != evaluated.payload.get(
        "holdout_rowset_sha256"
    ):
        raise ArtifactError("holdout parity rows do not match evaluation receipt")
    reference = [runtime.predict_home_probability(row["values"]) for row in rows]
    direct = [_direct_probability(runtime, row["values"]) for row in rows]
    gate = parity_gate(reference, direct)
    if not gate.accepted:
        raise ArtifactError(gate.reason or "MODEL_PARITY_FAILED")
    _receipt(
        output,
        "PARITY_VERIFIED",
        evaluated.sha256,
        {
            "evaluation_sha256": evaluated.sha256,
            "artifact_root": str(root.resolve()),
            "authority_sha256": evaluated.payload["authority_sha256"],
            "dataset_sha256": evaluated.payload["dataset_sha256"],
            "count": len(rows),
            "max_difference": max(abs(a - b) for a, b in zip(reference, direct, strict=True)),
            "model_sha256": evaluated.payload["model_sha256"],
            "canonical_model_artifact_sha256": evaluated.payload["canonical_model_artifact_sha256"],
            "holdout_rows_artifact_sha256": evaluated.payload["holdout_rows_artifact_sha256"],
            "holdout_rowset_sha256": evaluated.payload["holdout_rowset_sha256"],
            "holdout_label_sha256": evaluated.payload["holdout_label_sha256"],
            "baseline_sha256": evaluated.payload["baseline_sha256"],
        },
    )
    return 0


def promote(root: Path, output: Path, parity_path: Path, evaluation_path: Path) -> int:
    parity = _receipt_from(parity_path, "PARITY_VERIFIED")
    evaluated = _receipt_from(evaluation_path, "EVALUATED")
    if parity.predecessor_sha256 != evaluated.sha256:
        raise ArtifactError("parity receipt does not chain to evaluation")
    _require_root_authority(evaluated, root, "evaluation")
    _require_root_authority(parity, root, "parity")
    if parity.payload.get("authority_sha256") != evaluated.payload.get("authority_sha256"):
        raise ArtifactError("parity authority does not match evaluation authority")
    required = {
        "selection_sha256",
        "dataset_sha256",
        "artifact_root",
        "authority_sha256",
        "canonical_model_path",
        "model_sha256",
        "canonical_model_artifact_sha256",
        "holdout_rows_sha256",
        "holdout_rows_artifact_sha256",
        "holdout_rowset_sha256",
        "holdout_label_sha256",
        "baseline_sha256",
    }
    if not required.issubset(evaluated.payload):
        raise ArtifactError("evaluation receipt lacks required predecessor gates")
    for field in (
        "evaluation_sha256",
        "artifact_root",
        "authority_sha256",
        "dataset_sha256",
        "model_sha256",
        "canonical_model_artifact_sha256",
        "holdout_rows_artifact_sha256",
        "holdout_rowset_sha256",
        "holdout_label_sha256",
        "baseline_sha256",
    ):
        expected = evaluated.sha256 if field == "evaluation_sha256" else evaluated.payload[field]
        if parity.payload.get(field) != expected:
            raise ArtifactError("parity gate payload is inconsistent")
    _require_sha256(evaluated.payload["model_sha256"], "evaluation model_sha256")
    model = read_bound_json(
        str(evaluated.payload["canonical_model_path"]),
        str(evaluated.payload["canonical_model_artifact_sha256"]),
    )
    if model.get("model_sha256") != evaluated.payload["model_sha256"]:
        raise ArtifactError("promotion model does not match evaluation receipt")
    RuntimeModel.from_document(model)
    target = root / "promoted"
    if target.exists():
        raise ArtifactError("promoted model already exists")
    staging = root / ".promoted-staging"
    if staging.exists():
        raise ArtifactError("promotion staging already exists")
    staging.mkdir(parents=True)
    write_new_json(staging / "model.json", model)
    body = {
        "schema": "mlb_predictor.promoted.v1",
        "selection_sha256": evaluated.payload["selection_sha256"],
        "artifact_root": str(root.resolve()),
        "authority_sha256": evaluated.payload["authority_sha256"],
        "model_sha256": evaluated.payload["model_sha256"],
        "model_artifact_sha256": evaluated.payload["canonical_model_artifact_sha256"],
        "dataset_sha256": evaluated.payload["dataset_sha256"],
        "holdout_rows_sha256": evaluated.payload["holdout_rows_sha256"],
        "holdout_rowset_sha256": evaluated.payload["holdout_rowset_sha256"],
        "holdout_label_sha256": evaluated.payload["holdout_label_sha256"],
        "baseline_sha256": evaluated.payload["baseline_sha256"],
        "parity_sha256": parity.sha256,
    }
    write_new_json(staging / "manifest.json", {**body, "sha256": canonical_hash(body)})
    staging.replace(target)
    _receipt(output, "PROMOTED", parity.sha256, body)
    return 0


def _fetch(seasons: Iterable[int], root: Path, capability: HoldoutCapability | None = None):
    ingestor = HistoricalScheduleIngestor(
        MlbStatsClient(), observation_store=AppendOnlyObservationStore(root / "evidence")
    )
    return ingestor.seasons(seasons, holdout_capability=capability)


def _validate_games(games: Iterable[Any], seasons: Iterable[int]) -> None:
    values = tuple(games)
    expected = set(seasons)
    if {g.season for g in values} != expected or any(
        not g.observation_ids or not g.request_hashes for g in values
    ):
        raise ArtifactError("final decided schedule coverage or append-only evidence is incomplete")


def _rows(built: Receipt) -> list[dict[str, Any]]:
    doc = read_bound_json(
        str(built.payload["rows_path"]), str(built.payload["rows_artifact_sha256"])
    )
    rows = doc.get("rows")
    if (
        not isinstance(rows, list)
        or doc.get("sha256") != canonical_hash(rows)
        or canonical_hash(rows) != built.payload.get("rows_sha256")
        or len(rows) != built.payload.get("row_count")
        or any(not isinstance(row, Mapping) for row in rows)
    ):
        raise ArtifactError("TEAM rows artifact is invalid")
    return [dict(row) for row in rows]


def _load_games(root: Path, built: Receipt):
    from ..data.historical import HistoricalGame

    expected_path = root / "canonical-games.json"
    if Path(str(built.payload.get("games_path"))).resolve() != expected_path.resolve():
        raise ArtifactError("canonical games path does not match dataset receipt")
    doc = read_bound_json(expected_path, str(built.payload["games_artifact_sha256"]))
    games = doc.get("games")
    if (
        not isinstance(games, list)
        or doc.get("sha256") != canonical_hash(games)
        or canonical_hash(games) != built.payload.get("games_sha256")
        or len(games) != built.payload.get("game_count")
        or any(not isinstance(game, Mapping) for game in games)
    ):
        raise ArtifactError("canonical games artifact is invalid")
    from datetime import datetime

    try:
        return tuple(
            HistoricalGame(
                **{
                    **game,
                    "official_start_utc": datetime.fromisoformat(game["official_start_utc"]),
                    "completed_at": (
                        None
                        if game["completed_at"] is None
                        else datetime.fromisoformat(game["completed_at"])
                    ),
                }
            )
            for game in games
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError("canonical games artifact is malformed") from error


def _fit_predict(train: list[dict[str, Any]], valid: list[dict[str, Any]], c: float):
    if not train or not valid:
        raise ArtifactError("rolling split has no rows")
    x = np.asarray([r["values"] for r in train], dtype=np.float64)
    y = np.asarray(_labels(train), dtype=np.int64)
    if len(set(y)) != 2:
        raise ArtifactError("training rows require both label classes")
    imputation = np.nanmean(x, axis=0)
    imputation = np.where(np.isfinite(imputation), imputation, 0.0)
    x = np.where(np.isfinite(x), x, imputation)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    estimator = LogisticRegression(
        C=c,
        penalty="l2",
        dual=False,
        solver="liblinear",
        tol=1e-8,
        fit_intercept=True,
        intercept_scaling=1,
        class_weight=None,
        max_iter=2000,
        random_state=20260724,
    ).fit(scaled, y)
    vx = np.asarray([r["values"] for r in valid], dtype=np.float64)
    vx = np.where(np.isfinite(vx), vx, imputation)
    return tuple(float(v) for v in estimator.predict_proba(scaler.transform(vx))[:, 1]), (
        imputation,
        scaler,
        estimator,
        _pks(train),
    )


def _model(fitted: Any, candidate: Candidate, built: Receipt) -> dict[str, Any]:
    imp, scaler, estimator, pks = fitted
    return model_document(
        feature_order=TEAM_FEATURES,
        imputation=imp,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coefficients=estimator.coef_[0],
        intercept=float(estimator.intercept_[0]),
        schema_hash=canonical_hash(list(TEAM_FEATURES)),
        package_hash=built.payload["rows_sha256"],
        refit_rowset_sha256=canonical_hash(pks),
        game_type_contract_hash=canonical_hash(["R", "F", "D", "L", "W"]),
    )


def _candidate(value: Any) -> Candidate:
    if not isinstance(value, Mapping):
        raise ArtifactError("candidate artifact is invalid")
    candidate = Candidate(
        str(value.get("bundle")), int(value.get("window", 0)), float(value.get("c", 0))
    )
    if candidate.as_lock_value() != dict(value):
        raise ArtifactError("candidate artifact is invalid")
    return candidate


def _pks(rows):
    return tuple(sorted(int(r["game_pk"]) for r in rows))


def _require_sha256(value: object, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ArtifactError(f"invalid {name}")


def _require_root_authority(receipt: Receipt, root: Path, source: str) -> None:
    artifact_root = receipt.payload.get("artifact_root")
    dataset_sha256 = receipt.payload.get("dataset_sha256")
    authority_sha256 = receipt.payload.get("authority_sha256")
    if not isinstance(artifact_root, str) or Path(artifact_root).resolve() != root.resolve():
        raise ArtifactError(f"{source} is bound to a different artifact root")
    _require_sha256(dataset_sha256, f"{source} dataset_sha256")
    _require_sha256(authority_sha256, f"{source} authority_sha256")
    if authority_sha256 != canonical_hash(
        {"artifact_root": str(root.resolve()), "dataset_sha256": dataset_sha256}
    ):
        raise ArtifactError(f"{source} authority is invalid")


def _labels(rows):
    return tuple(int(r["home_win"]) for r in sorted(rows, key=lambda r: int(r["game_pk"])))


def _baseline(rows):
    return float(np.mean(_labels(rows)))


def _receipt(path, state, predecessor, payload):
    write_new_json(
        path,
        Receipt.create(state=state, predecessor_sha256=predecessor, payload=payload).document(),
    )


def _receipt_from(path, state):
    receipt = Receipt.parse(read_json(path))
    if receipt.state != state:
        raise ArtifactError(f"expected {state} receipt")
    return receipt


def _terminal(path, state, reason, predecessor=None, evidence: Mapping[str, Any] | None = None):
    payload = {"decision": state, "reason": reason}
    if evidence is not None:
        payload["evidence"] = dict(evidence)
    _receipt(path, state, predecessor, payload)
    return 1


def _holdout_rows(path: Path) -> list[_PredictionRow]:
    return _holdout_rows_document(read_json(path))


def _holdout_rows_document(
    document: Mapping[str, Any], expected_rows_sha256: str | None = None
) -> list[_PredictionRow]:
    rows = document.get("rows")
    if (
        not isinstance(rows, list)
        or document.get("sha256") != canonical_hash(rows)
        or (expected_rows_sha256 is not None and canonical_hash(rows) != expected_rows_sha256)
    ):
        raise ArtifactError("holdout TEAM rows artifact is invalid")
    return _prediction_rows(rows)


def _prediction_rows(rows: Iterable[object]) -> list[_PredictionRow]:
    validated: list[_PredictionRow] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ArtifactError("holdout TEAM row must be an object")
        game_pk: object = row.get("game_pk")
        values: object = row.get("values")
        if isinstance(game_pk, bool) or not isinstance(game_pk, int):
            raise ArtifactError("holdout TEAM row game_pk must be an integer")
        if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
            raise ArtifactError("holdout TEAM row values must be a numeric sequence")
        vector: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ArtifactError("holdout TEAM row values must be a numeric sequence")
            vector.append(float(value))
        validated.append({"game_pk": game_pk, "values": tuple(vector)})
    if not validated:
        raise ArtifactError("holdout TEAM rows must be nonempty")
    ordered = sorted(validated, key=lambda row: row["game_pk"])
    if len({row["game_pk"] for row in ordered}) != len(ordered):
        raise ArtifactError("holdout TEAM row game_pks must be unique")
    return ordered


def _direct_probability(model, values):
    import math

    score = model.intercept
    for value, imp, mean, scale, coefficient in zip(
        values, model.imputation, model.mean, model.scale, model.coefficients, strict=True
    ):
        score += (
            coefficient * ((imp if value is None or math.isnan(value) else value) - mean) / scale
        )
    return min(1.0 - model.epsilon, max(model.epsilon, 1 / (1 + math.exp(-score))))
