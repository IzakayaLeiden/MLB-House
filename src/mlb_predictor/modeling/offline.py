"""Offline, file-backed training lifecycle rooted at an artifact directory."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urlparse

import numpy as np
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from ..data.collector import AppendOnlyObservationStore
from ..data.historical import HistoricalDuplicateConflictError, HistoricalScheduleIngestor
from ..errors import PredecessorMismatchError, PredecessorMissingError
from ..features.historical import build_historical_team_rows
from ..mlb.client import (
    MlbClientError,
    MlbStatsClient,
    PhysicalAttemptFinished,
    PhysicalAttemptStarted,
    RetryPolicy,
)
from .artifact import (
    ArtifactError,
    DigestSet,
    PublicationState,
    Receipt,
    artifact_sha256,
    canonical_hash,
    canonical_json_bytes,
    publish_blob,
    publish_receipt,
    read_committed_blob,
    read_json,
    recover_publication,
    write_new_json,
)
from .authority import (
    AttemptClaim,
    AuthorityStatus,
    MhalAuthority,
    OpenClaim,
    RejectionTombstone,
    SelectionRegistration,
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
from .runtime import PromotedBundle, RuntimeModel, model_document, model_semantic_sha256
from .splits import final_refit_bounds, rolling_origin_folds


class HistoricalCoverageError(ArtifactError):
    """Expected incomplete final schedule coverage from the historical source."""


@dataclass(frozen=True)
class LifecycleContext:
    """Validated command authority, supplied only by the lifecycle adapter."""

    run_id: str
    source_commit: str
    config_sha256: str
    contract_id: str
    authority_uri: str
    authority: MhalAuthority
    candidate_policy_approver_ids: tuple[str, ...] = ()
    holdout_base_url: str | None = None
    holdout_timeout_seconds: float = 30.0
    historical_max_retries: int = 3
    holdout_client_version: str = "mlb-predictor-pr1/1"

    @property
    def lineage_id(self) -> str:
        return (
            "lineage-"
            + canonical_hash({"run_id": self.run_id, "source_commit": self.source_commit})[:32]
        )

    @property
    def sealed_at(self) -> str:
        return "2024-12-31T23:59:59Z"

    @property
    def knowledge_at(self) -> str:
        return "2025-01-01T00:00:00Z"


_ACTIVE_CONTEXT: ContextVar[LifecycleContext | None] = ContextVar(
    "offline_lifecycle_context", default=None
)


@contextmanager
def lifecycle_context(context: LifecycleContext):
    token = _ACTIVE_CONTEXT.set(context)
    try:
        yield
    finally:
        _ACTIVE_CONTEXT.reset(token)


def _require_context() -> LifecycleContext:
    context = _ACTIVE_CONTEXT.get()
    if context is None:
        raise ArtifactError("lifecycle authority context is required")
    return context


def _authority_failure(status: AuthorityStatus, denied: str) -> None:
    from ..errors import AuthorityDeniedError, AuthorityUnavailableError

    if status is AuthorityStatus.UNAVAILABLE:
        raise AuthorityUnavailableError("AUTHORITY_UNAVAILABLE")
    raise AuthorityDeniedError(denied)


def _validate_context_binding(receipt: Receipt, context: LifecycleContext) -> None:
    payload = receipt.payload
    for field, expected in (
        ("run_id", context.run_id),
        ("source_commit", context.source_commit),
        ("config_sha256", context.config_sha256),
        ("contract_id", context.contract_id),
        ("authority_uri", context.authority_uri),
    ):
        if payload.get(field) != expected:
            raise ArtifactError(f"predecessor {field} does not match lifecycle context")


def _require_receipt_root(receipt: Receipt, root: Path, source: str) -> None:
    if receipt.payload.get("root_identity") != str(root.resolve()):
        raise ArtifactError(f"{source} is bound to a different artifact root")


def _registered_selection_sha256(
    context: LifecycleContext, selection_path: Path, selected: Receipt
) -> str:
    """Bind MHAL's selection record to the receipt descriptors before holdout use."""
    result = context.authority.get_lineage_state(context.contract_id, context.lineage_id)
    if result.status is AuthorityStatus.UNAVAILABLE:
        _authority_failure(result.status, "AUTHORITY_SELECTION_BINDING_DENIED")
    if (
        result.status is not AuthorityStatus.EXISTS_SAME
        or result.lineage_state is None
        or result.lineage_state.selection is None
    ):
        raise ArtifactError("AUTHORITY_SELECTION_BINDING_DENIED")
    registration = result.lineage_state.selection
    receipt_document, selection_digests = _receipt_blob(selection_path, "receipt", role="receipt")
    if canonical_json_bytes(receipt_document) != canonical_json_bytes(selected.document()):
        raise ArtifactError("AUTHORITY_SELECTION_BINDING_DENIED")
    _, model_digests = _receipt_blob(selection_path, "preholdout_model", role="model")
    lock_path = selection_path.parent / "candidate-lock.json"
    dataset_path = selection_path.parent / "dataset.json"
    lock = _receipt_from(lock_path, "CANDIDATES_SEALED")
    built = _receipt_from(dataset_path, "DATASET_BUILT")
    config_binding, config_digests = _receipt_blob(lock_path, "config_binding")
    policy, policy_digests = _receipt_blob(lock_path, "candidate_policy")
    dataset_digests = DigestSet.for_json(built.document(), semantic_document=built.document())
    if (
        selected.predecessor_sha256 != lock.sha256
        or lock.predecessor_sha256 != built.sha256
        or config_binding != {"config_sha256": context.config_sha256}
        or policy_digests.canonical_sha256 != lock.payload.get("candidate_policy_artifact_sha256")
        or policy.get("sha256") != lock.payload.get("candidate_policy_sha256")
        or registration.contract_id != context.contract_id
        or registration.lineage_id != context.lineage_id
        or registration.source_commit != context.source_commit
        or registration.config_semantic_sha256 != context.config_sha256
        or registration.config_canonical_sha256 != config_digests.canonical_sha256
        or registration.config_stored_sha256 != config_digests.stored_sha256
        or registration.dataset_semantic_sha256 != dataset_digests.semantic_sha256
        or registration.dataset_canonical_sha256 != dataset_digests.canonical_sha256
        or registration.dataset_stored_sha256 != dataset_digests.stored_sha256
        or registration.candidate_policy_semantic_sha256
        != (policy_digests.semantic_sha256 or policy_digests.canonical_sha256)
        or registration.candidate_policy_canonical_sha256 != policy_digests.canonical_sha256
        or registration.candidate_policy_stored_sha256 != policy_digests.stored_sha256
        or registration.selection_semantic_sha256
        != (selection_digests.semantic_sha256 or selection_digests.canonical_sha256)
        or registration.selection_canonical_sha256 != selection_digests.canonical_sha256
        or registration.selection_stored_sha256 != selection_digests.stored_sha256
        or registration.model_semantic_sha256 != selected.payload.get("model_sha256")
        or registration.model_canonical_sha256 != model_digests.canonical_sha256
        or registration.model_stored_sha256 != model_digests.stored_sha256
        or tuple(policy.get("approver_ids", ())) != registration.approver_signatures
        or registration.sealed_at != context.sealed_at
        or registration.first_knowledge_at != context.knowledge_at
        or registration.policy_version != "v1"
    ):
        raise ArtifactError("AUTHORITY_SELECTION_BINDING_DENIED")
    return DigestSet.for_json(registration.__dict__).stored_sha256


def _require_authority_available(context: LifecycleContext) -> None:
    """Perform the authority read before a stage touches lifecycle storage."""
    result = context.authority.get_lineage_state(context.contract_id, context.lineage_id)
    if result.status is AuthorityStatus.UNAVAILABLE:
        _authority_failure(result.status, "AUTHORITY_UNAVAILABLE")


def _require_active_authority(context: LifecycleContext) -> None:
    result = context.authority.get_lineage_state(context.contract_id, context.lineage_id)
    if result.status is AuthorityStatus.UNAVAILABLE:
        _authority_failure(result.status, "AUTHORITY_LINEAGE_NOT_ACTIVE")
    if (
        result.status is not AuthorityStatus.EXISTS_SAME
        or result.lineage_state is None
        or result.lineage_state.selection is None
        or result.lineage_state.open_claim is None
        or result.lineage_state.attempt_claim is None
        or result.lineage_state.tombstone is not None
    ):
        raise ArtifactError("AUTHORITY_LINEAGE_NOT_ACTIVE")
    selection = result.lineage_state.selection
    open_claim = result.lineage_state.open_claim
    attempt_claim = result.lineage_state.attempt_claim
    assert selection is not None and open_claim is not None and attempt_claim is not None
    if (
        open_claim.selection_registration_stored_sha256
        != DigestSet.for_json(selection.__dict__).stored_sha256
        or attempt_claim.open_claim_stored_sha256
        != DigestSet.for_json(open_claim.__dict__).stored_sha256
    ):
        raise ArtifactError("AUTHORITY_LINEAGE_NOT_ACTIVE")


@dataclass(frozen=True)
class _DurableHoldoutAttemptObserver:
    root: Path
    operation_id: str

    def on_attempt_started(self, event: PhysicalAttemptStarted) -> None:
        publish_blob(
            self.root,
            {
                "schema": "mlb_predictor.holdout-attempt-event.v2",
                "event": "started",
                "endpoint": event.endpoint,
                "request_hash": event.request_hash,
                "logical_request_id": event.logical_request_id,
                "url_sha256": event.url_sha256,
                "base_url_sha256": event.base_url_sha256,
                "retry_policy_sha256": event.retry_policy_sha256,
                "client_version": event.client_version,
                "attempt": event.attempt,
                "timeout": event.timeout,
                "started_at": event.started_at.isoformat(),
            },
            operation_id=self.operation_id,
            role="content",
        )

    def on_attempt_finished(self, event: PhysicalAttemptFinished) -> None:
        publish_blob(
            self.root,
            {
                "schema": "mlb_predictor.holdout-attempt-event.v2",
                "event": "finished",
                "endpoint": event.endpoint,
                "request_hash": event.request_hash,
                "logical_request_id": event.logical_request_id,
                "url_sha256": event.url_sha256,
                "base_url_sha256": event.base_url_sha256,
                "retry_policy_sha256": event.retry_policy_sha256,
                "client_version": event.client_version,
                "attempt": event.attempt,
                "timeout": event.timeout,
                "started_at": event.started_at.isoformat(),
                "finished_at": event.finished_at.isoformat(),
                "outcome": event.outcome,
                "status": event.status,
                "error_type": event.error_type,
                "response_sha256": event.response_sha256,
                "response_size": event.response_size,
                "retry_delay_seconds": event.retry_delay_seconds,
                "retry_reason": event.retry_reason,
            },
            operation_id=self.operation_id,
            role="content",
        )


def _holdout_client(context: LifecycleContext, root: Path, operation_id: str) -> MlbStatsClient:
    if context.authority_uri != "synthetic://local-pr1":
        raise ArtifactError("HOLDOUT_SYNTHETIC_CONTEXT_REQUIRED")
    if context.holdout_base_url is None:
        raise ArtifactError("HOLDOUT_CLIENT_CONFIGURATION_REQUIRED")
    parsed = urlparse(context.holdout_base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.port
    ):
        raise ArtifactError("HOLDOUT_LOOPBACK_BASE_URL_REQUIRED")
    if context.holdout_client_version != "mlb-predictor-pr1/1":
        raise ArtifactError("HOLDOUT_CLIENT_VERSION_REQUIRED")
    return MlbStatsClient(
        base_url=context.holdout_base_url,
        client_version=context.holdout_client_version,
        timeout=context.holdout_timeout_seconds,
        retry_policy=RetryPolicy(max_retries=0),
        attempt_observer=_DurableHoldoutAttemptObserver(root, operation_id),
    )


def _historical_client(context: LifecycleContext) -> MlbStatsClient:
    if context.holdout_base_url is None:
        raise ArtifactError("HISTORICAL_CLIENT_CONFIGURATION_REQUIRED")
    return MlbStatsClient(
        base_url=context.holdout_base_url,
        client_version=context.holdout_client_version,
        timeout=context.holdout_timeout_seconds,
        retry_policy=RetryPolicy(max_retries=context.historical_max_retries),
    )


class _PredictionRow(TypedDict):
    game_pk: int
    values: tuple[float, ...]


@dataclass
class SklearnPipelineParityOracle:
    """Independent sklearn implementation used only for sealed parity evidence."""

    imputer: SimpleImputer
    scaler: StandardScaler
    estimator: LogisticRegression
    train_game_pks: tuple[int, ...]

    @classmethod
    def fit(cls, train: list[dict[str, Any]], c: float) -> SklearnPipelineParityOracle:
        if not train:
            raise ArtifactError("parity oracle requires training rows")
        x = np.asarray([row["values"] for row in train], dtype=np.float64)
        y = np.asarray(_labels(train), dtype=np.int64)
        if len(set(y)) != 2:
            raise ArtifactError("parity oracle training requires both label classes")
        imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
        imputed = imputer.fit_transform(x)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(imputed)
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
        return cls(imputer, scaler, estimator, _pks(train))

    def predict(self, rows: list[dict[str, Any]]) -> tuple[float, ...]:
        if not rows:
            raise ArtifactError("parity oracle requires prediction rows")
        x = np.asarray([row["values"] for row in rows], dtype=np.float64)
        transformed = self.scaler.transform(self.imputer.transform(x))
        return tuple(float(value) for value in self.estimator.predict_proba(transformed)[:, 1])


HISTORICAL_SEASONS = tuple(range(2014, 2025))
HOLDOUT_SEASON = 2025


def paths(root: Path) -> dict[str, Path]:
    return {
        name: root / name
        for name in (
            "availability-audit.json",
            "dataset.json",
            "candidate-lock.json",
            "selection.json",
            "holdout-open.json",
            "evaluation.json",
            "parity.json",
            "promoted.json",
        )
    }


def audit(root: Path, output: Path) -> int:
    context = _require_context()
    _require_authority_available(context)
    client = _historical_client(context)
    try:
        games = _fetch(HISTORICAL_SEASONS, root, client=client)
        _validate_games(games, HISTORICAL_SEASONS)
    except HistoricalDuplicateConflictError:
        return _terminal(output, "NO_GO", "HISTORICAL_DUPLICATE_CONFLICT")
    except HistoricalCoverageError:
        return _terminal(output, "NO_GO", "HISTORICAL_COVERAGE_FAILED")
    except MlbClientError:
        return _terminal(output, "NO_GO", "HISTORICAL_COVERAGE_FAILED")
    if any(game.completed_at is None for game in games):
        return _terminal(output, "NO_GO", "HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE")
    evidence = sorted({oid for game in games for oid in game.observation_ids})
    if not evidence:
        return _terminal(output, "NO_GO", "HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE")
    game_docs = [game.as_dict() for game in games]
    audited_games_path = root / "audited-historical-games.json"
    audited_games_document = {"games": game_docs, "sha256": canonical_hash(game_docs)}
    _write_exact_json(audited_games_path, audited_games_document)
    audited_games_artifact_sha256 = artifact_sha256(audited_games_path)
    _receipt(
        output,
        "AVAILABILITY_AUDITED",
        None,
        {
            "seasons": list(HISTORICAL_SEASONS),
            "game_count": len(games),
            "games_sha256": canonical_hash(game_docs),
            "audited_games_path": str(audited_games_path),
            "audited_games_artifact_sha256": audited_games_artifact_sha256,
            "evidence_ids": evidence,
            "evidence_sha256": canonical_hash(evidence),
            "game_type_contract": ["R", "F", "D", "L", "W"],
            "decision": "GO",
        },
        artifact_documents={"audited_games": audited_games_document},
    )
    return 0


def dataset(root: Path, output: Path, audit_path: Path) -> int:
    context = _require_context()
    _require_authority_available(context)
    audited = _receipt_from(audit_path, "AVAILABILITY_AUDITED")
    audited_document, audited_digests = _receipt_blob(audit_path, "audited_games")
    if audited_digests.canonical_sha256 != audited.payload.get("audited_games_artifact_sha256"):
        raise ArtifactError("audited historical games artifact is invalid")
    games = _games_from_document(audited_document, "audited historical games")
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
    game_document = {"games": game_docs, "sha256": canonical_hash(game_docs)}
    row_document = {"rows": row_docs, "sha256": canonical_hash(row_docs)}
    _write_exact_json(game_path, game_document)
    _write_exact_json(row_path, row_document)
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
    _receipt(
        output,
        "DATASET_BUILT",
        audited.sha256,
        payload,
        artifact_documents={"canonical_games": game_document, "team_rows": row_document},
    )
    return 0


def seal(root: Path, output: Path, dataset_path: Path, config_sha256: str) -> int:
    context = _require_context()
    _require_authority_available(context)
    built = _receipt_from(dataset_path, "DATASET_BUILT")
    _require_receipt_root(built, root, "dataset")
    candidates = enumerate_candidates(context_eligible=False, starter_eligible=False)
    if len(candidates) != 12:
        raise ArtifactError("TEAM candidate contract mismatch")
    lock = [candidate.as_lock_value() for candidate in candidates]
    if not context.candidate_policy_approver_ids or any(
        not isinstance(approver_id, str) or not approver_id.strip()
        for approver_id in context.candidate_policy_approver_ids
    ):
        raise ArtifactError("candidate policy requires explicit approver ids")
    excluded_reason = "REQUIRED_POINT_IN_TIME_FEATURE_LINEAGE_UNAVAILABLE"
    policy_body = {
        "allowed_bundles": ["T"],
        "approver_ids": list(context.candidate_policy_approver_ids),
        "candidate_count": len(lock),
        "evidence_contract_hashes": {
            "config_sha256": config_sha256,
            "dataset_schema_hash": built.payload["schema_hash"],
        },
        "excluded_bundles": {
            "TC": excluded_reason,
            "TCS": excluded_reason,
            "TS": excluded_reason,
        },
        "policy_owner": "Model Governance",
        "schema": "mlb-predictor.candidate-policy/v1",
        "version": 1,
    }
    policy = {**policy_body, "sha256": canonical_hash(policy_body)}
    config_binding = {"config_sha256": config_sha256}
    config_digests = DigestSet.for_json(config_binding)
    policy_path = root / "candidate-policy.json"
    _write_exact_json(policy_path, policy)
    _receipt(
        output,
        "CANDIDATES_SEALED",
        built.sha256,
        {
            "dataset_sha256": built.sha256,
            "dataset_rows_sha256": built.payload["rows_sha256"],
            "config_sha256": config_sha256,
            "config_canonical_sha256": config_digests.canonical_sha256,
            "config_stored_sha256": config_digests.stored_sha256,
            "candidate_policy_path": str(policy_path),
            "candidate_policy_artifact_sha256": artifact_sha256(policy_path),
            "candidate_policy_sha256": policy["sha256"],
            "candidates": lock,
            "candidates_sha256": canonical_hash(lock),
            "zero_read_season": HOLDOUT_SEASON,
        },
        artifact_documents={"candidate_policy": policy, "config_binding": config_binding},
    )
    return 0


def select(root: Path, output: Path, lock_path: Path, dataset_path: Path) -> int:
    context = _require_context()
    _require_authority_available(context)
    lock = _receipt_from(lock_path, "CANDIDATES_SEALED")
    built = _receipt_from(dataset_path, "DATASET_BUILT")
    _require_receipt_root(lock, root, "candidate lock")
    _require_receipt_root(built, root, "dataset")
    _validate_context_binding(lock, context)
    _validate_context_binding(built, context)
    if lock.predecessor_sha256 != built.sha256:
        raise PredecessorMismatchError("PREDECESSOR_MISMATCH")
    policy, policy_digests = _receipt_blob(lock_path, "candidate_policy")
    if policy_digests.canonical_sha256 != lock.payload.get("candidate_policy_artifact_sha256"):
        raise ArtifactError("sealed candidate policy is invalid")
    policy_body = {key: value for key, value in policy.items() if key != "sha256"}
    if (
        policy_digests.canonical_sha256 != lock.payload.get("candidate_policy_artifact_sha256")
        or policy.get("sha256") != canonical_hash(policy_body)
        or policy.get("sha256") != lock.payload.get("candidate_policy_sha256")
        or policy.get("schema") != "mlb-predictor.candidate-policy/v1"
        or policy.get("allowed_bundles") != ["T"]
        or policy.get("candidate_count") != 12
        or not policy.get("approver_ids")
    ):
        raise ArtifactError("sealed candidate policy is invalid")
    rows = _rows(dataset_path, built)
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
    model_digests = DigestSet.for_json(model, semantic_document=model)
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
        "model_sha256": model_semantic_sha256(model),
        "model_artifact_sha256": model_digests.canonical_sha256,
        "dataset_sha256": built.sha256,
        "artifact_root": str(root.resolve()),
        "authority_sha256": canonical_hash(
            {"artifact_root": str(root.resolve()), "dataset_sha256": built.sha256}
        ),
    }
    selection_document = _receipt_document(output, "SELECTED", lock.sha256, selection)
    selection_digests = DigestSet.for_json(selection_document, semantic_document=selection_document)
    config_binding, config_digests = _receipt_blob(lock_path, "config_binding")
    if (
        config_binding != {"config_sha256": context.config_sha256}
        or config_digests.canonical_sha256 != lock.payload.get("config_canonical_sha256")
        or config_digests.stored_sha256 != lock.payload.get("config_stored_sha256")
    ):
        raise ArtifactError("sealed config binding is invalid")
    dataset_digests = DigestSet.for_json(built.document(), semantic_document=built.document())
    policy_digests = DigestSet.for_json(policy, semantic_document=policy)
    registration = SelectionRegistration(
        context.contract_id,
        context.lineage_id,
        context.source_commit,
        context.config_sha256,
        config_digests.canonical_sha256,
        config_digests.stored_sha256,
        dataset_digests.semantic_sha256 or dataset_digests.canonical_sha256,
        dataset_digests.canonical_sha256,
        dataset_digests.stored_sha256,
        policy_digests.semantic_sha256 or policy_digests.canonical_sha256,
        policy_digests.canonical_sha256,
        policy_digests.stored_sha256,
        selection_digests.semantic_sha256 or selection_digests.canonical_sha256,
        selection_digests.canonical_sha256,
        selection_digests.stored_sha256,
        model_semantic_sha256(model),
        model_digests.canonical_sha256,
        model_digests.stored_sha256,
        context.sealed_at,
        context.knowledge_at,
        "v1",
        context.candidate_policy_approver_ids,
    )
    result = context.authority.register_selection(registration)
    if result.status not in (AuthorityStatus.CREATED, AuthorityStatus.EXISTS_SAME):
        _authority_failure(result.status, "AUTHORITY_SELECTION_DENIED")
    _receipt(
        output,
        "SELECTED",
        lock.sha256,
        selection,
        artifact_documents={"preholdout_model": model},
    )
    return 0


def open_holdout(output: Path, selection_path: Path) -> int:
    context = _require_context()
    _require_authority_available(context)
    selected = _receipt_from(selection_path, "SELECTED")
    _validate_context_binding(selected, context)
    if (
        Path(str(selected.payload.get("artifact_root"))).resolve()
        != selection_path.parent.resolve()
    ):
        raise ArtifactError("holdout authority is bound to a different artifact root")
    registration_stored_sha256 = _registered_selection_sha256(context, selection_path, selected)
    result = context.authority.claim_open(
        OpenClaim(
            context.contract_id,
            context.lineage_id,
            registration_stored_sha256,
        )
    )
    if result.status not in (AuthorityStatus.CREATED, AuthorityStatus.EXISTS_SAME):
        _authority_failure(result.status, "AUTHORITY_OPEN_DENIED")
    opened, capability = Lifecycle.from_receipt(selected.document()).open_holdout(
        {
            "season": HOLDOUT_SEASON,
            "selection_sha256": selected.sha256,
            "authority_sha256": selected.payload.get("authority_sha256"),
        }
    )
    if capability.season != HOLDOUT_SEASON:
        raise ArtifactError("holdout capability mismatch")
    _receipt(output, "HOLDOUT_OPENED", selected.sha256, dict(opened.receipt.payload))
    return 0


def evaluate_holdout(
    root: Path, output: Path, opened_path: Path, selection_path: Path, dataset_path: Path
) -> int:
    context = _require_context()
    _require_authority_available(context)
    opened = _receipt_from(opened_path, "HOLDOUT_OPENED")
    selected = _receipt_from(selection_path, "SELECTED")
    _validate_context_binding(opened, context)
    _validate_context_binding(selected, context)
    _require_receipt_root(opened, root, "holdout receipt")
    _require_receipt_root(selected, root, "selection")
    if opened.predecessor_sha256 != selected.sha256:
        raise PredecessorMismatchError("PREDECESSOR_MISMATCH")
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
    _validate_context_binding(built, context)
    _require_receipt_root(built, root, "dataset")
    if selected.payload.get("dataset_sha256") != built.sha256:
        raise ArtifactError("selected dataset does not match evaluation dataset")
    _require_sha256(selected.payload.get("model_sha256"), "selected model_sha256")
    _require_sha256(selected.payload.get("model_artifact_sha256"), "selected model_artifact_sha256")
    committed_output = output.parent / "receipts" / output.name
    if committed_output.exists():
        previous = Receipt.parse(_committed_receipt_document(output))
        _validate_context_binding(previous, context)
        _require_receipt_root(previous, root, "evaluation")
        if previous.state == "EVALUATED":
            if (
                previous.payload.get("selection_sha256") != selected.sha256
                or previous.payload.get("dataset_sha256") != built.sha256
            ):
                raise ArtifactError("existing evaluation output does not match requested lineage")
            return 0
        if previous.state == "REJECTED":
            return 1
        raise ArtifactError("existing evaluation output has an invalid state")
    _rows(dataset_path, built)
    capability = HoldoutCapability(opened.sha256)
    attempt_lifecycle = Lifecycle.from_receipt(opened.document()).attempt_acquisition(
        capability,
        {
            "season": HOLDOUT_SEASON,
            "selection_sha256": selected.sha256,
            "dataset_sha256": built.sha256,
            "artifact_root": str(root.resolve()),
            "authority_sha256": selected.payload["authority_sha256"],
            "retry_policy": {"max_retries": 0},
        },
    )
    attempt = attempt_lifecycle.receipt
    registration_stored_sha256 = _registered_selection_sha256(context, selection_path, selected)
    open_claim = OpenClaim(
        context.contract_id,
        context.lineage_id,
        registration_stored_sha256,
    )
    open_claim_stored_sha256 = DigestSet.for_json(open_claim.__dict__).stored_sha256
    attempt_claim = AttemptClaim(
        context.contract_id,
        context.lineage_id,
        "attempt-" + opened.sha256[:32],
        open_claim_stored_sha256,
    )
    attempt_claim_stored_sha256 = DigestSet.for_json(attempt_claim.__dict__).stored_sha256
    physical_operation_id = f"{context.run_id}-holdout-physical-{opened.sha256[:32]}"
    recovery = recover_publication(root, "evaluation.json", operation_id=physical_operation_id)
    replayed_games = _replay_holdout_response(recovery, attempt.sha256)
    recovery_status = _holdout_recovery_status(recovery)
    if recovery.state is PublicationState.COMMITTED:
        raise ArtifactError("evaluation publication exists without committed evaluation receipt")
    if replayed_games is None and recovery_status == "failed":
        return _terminal(output, "REJECTED", "HOLDOUT_ACQUISITION_FAILED", attempt.sha256)
    if replayed_games is None and recovery_status == "unknown":
        return _terminal(
            output,
            "REJECTED",
            "ACQUISITION_OUTCOME_UNKNOWN",
            attempt.sha256,
        )
    result = context.authority.claim_attempt(attempt_claim)
    if replayed_games is None and result.status not in (
        AuthorityStatus.CREATED,
        AuthorityStatus.EXISTS_SAME,
    ):
        _authority_failure(result.status, "AUTHORITY_ATTEMPT_DENIED")
    if replayed_games is None and result.status is AuthorityStatus.EXISTS_SAME:
        return _terminal(
            output,
            "REJECTED",
            "ACQUISITION_OUTCOME_UNKNOWN",
            attempt.sha256,
        )
    if replayed_games is not None and result.status is not AuthorityStatus.EXISTS_SAME:
        _authority_failure(result.status, "AUTHORITY_ATTEMPT_DENIED")
    if replayed_games is None:
        publish_blob(
            root,
            {
                "schema": "mlb_predictor.holdout-attempt-intent.v1",
                "attempt_receipt": attempt.document(),
                "holdout_open_receipt_sha256": opened.sha256,
                "selection_receipt_sha256": selected.sha256,
                "dataset_receipt_sha256": built.sha256,
                "operation_id": physical_operation_id,
            },
            operation_id=physical_operation_id,
            role="content",
        )
        client = _holdout_client(context, root, physical_operation_id)
        try:
            games = _fetch((HOLDOUT_SEASON,), root, capability, client=client)
        except MlbClientError:
            return _terminal(output, "REJECTED", "HOLDOUT_ACQUISITION_FAILED", attempt.sha256)
        game_docs = [game.as_dict() for game in games]
        successful_event = _successful_attempt_event(
            recover_publication(root, "evaluation.json", operation_id=physical_operation_id)
        )
        if successful_event is None:
            return _terminal(output, "REJECTED", "ACQUISITION_OUTCOME_UNKNOWN", attempt.sha256)
        publish_blob(
            root,
            {
                "schema": "mlb_predictor.holdout-attempt-response.v1",
                "attempt_receipt_sha256": attempt.sha256,
                "response_sha256": successful_event["response_sha256"],
                "response_size": successful_event["response_size"],
                "games": game_docs,
                "games_sha256": canonical_hash(game_docs),
            },
            operation_id=physical_operation_id,
            role="content",
        )
    else:
        games = replayed_games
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
    acquired = (
        Lifecycle.from_receipt(attempt.document())
        .record_acquisition(capability, acquisition_payload)
        .receipt
    )
    try:
        _validate_games(games, (HOLDOUT_SEASON,))
    except HistoricalCoverageError:
        return _terminal(
            output,
            "REJECTED",
            "HOLDOUT_SCHEMA_FAILED",
            acquired.sha256,
            {"acquisition_sha256": acquired.sha256},
        )
    if any(game.completed_at is None for game in games):
        return _terminal(
            output,
            "REJECTED",
            "HOLDOUT_SCHEMA_FAILED",
            acquired.sha256,
            {"acquisition_sha256": acquired.sha256},
        )
    all_games = _load_games(dataset_path, built) + games
    holdout_rows = [
        row.as_dict()
        for row in build_historical_team_rows(all_games)
        if row.season == HOLDOUT_SEASON
    ]
    ordered_holdout_rows = _prediction_rows(holdout_rows)
    if len(ordered_holdout_rows) != len(games):
        raise ArtifactError("HOLDOUT_TEAM_ROW_COVERAGE_FAILED")
    model, model_digests = _receipt_blob(selection_path, "preholdout_model", role="model")
    if model_digests.canonical_sha256 != selected.payload.get("model_artifact_sha256"):
        raise ArtifactError("selected model artifact is invalid")
    if model_semantic_sha256(model) != selected.payload.get("model_sha256"):
        raise ArtifactError("selected model does not match sealed model hash")
    runtime = RuntimeModel.from_document(model)
    final_rows = [
        row
        for row in _rows(dataset_path, built)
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
    parity_oracle = SklearnPipelineParityOracle.fit(final_rows, chosen.c)
    sklearn_reference = parity_oracle.predict([dict(row) for row in ordered_holdout_rows])
    second = evaluate(
        _pks(holdout_rows),
        _labels(holdout_rows),
        sklearn_reference,
        baseline,
    )
    performance = performance_gate(first)
    repeated_model_sha256 = model_semantic_sha256(repeated)
    reproducible = reproducibility_gate(
        first,
        second,
        first_model_sha256=model_semantic_sha256(model),
        second_model_sha256=repeated_model_sha256,
    )
    if not performance.accepted or not reproducible.accepted:
        return _terminal(
            output,
            "REJECTED",
            "HOLDOUT_PERFORMANCE_FAILED" if not performance.accepted else "REPRODUCIBILITY_FAILED",
            acquired.sha256,
            {
                "model_log_loss": first.model_log_loss,
                "baseline_log_loss": first.baseline_log_loss,
                "performance_criterion": "model_log_loss <= baseline_log_loss * relative_threshold",
                "relative_threshold": RELATIVE_GATE,
                "reproducibility_delta": abs(first.model_log_loss - second.model_log_loss),
                "reproducibility_tolerance": REPRODUCIBILITY_TOLERANCE,
                "model_sha256": model_semantic_sha256(model),
                "repeated_model_sha256": repeated_model_sha256,
                "holdout_rowset_sha256": canonical_hash(_pks(holdout_rows)),
                "holdout_label_sha256": canonical_hash(_labels(holdout_rows)),
            },
        )
    canonical = root / "canonical-model.json"
    holdout_path = root / "holdout-team-rows.json"
    holdout_document = {"rows": holdout_rows, "sha256": canonical_hash(holdout_rows)}
    _write_exact_json(canonical, model)
    _write_exact_json(holdout_path, holdout_document)
    _receipt(
        output,
        "EVALUATED",
        acquired.sha256,
        {
            "evaluation": first.__dict__,
            "selection_sha256": selected.sha256,
            "dataset_sha256": built.sha256,
            "candidate_lock_receipt_sha256": selected.predecessor_sha256,
            "holdout_open_receipt_sha256": opened.sha256,
            "artifact_root": str(root.resolve()),
            "authority_sha256": selected.payload["authority_sha256"],
            "authority_selection_registration_stored_sha256": registration_stored_sha256,
            "authority_open_claim_stored_sha256": open_claim_stored_sha256,
            "authority_attempt_claim_stored_sha256": attempt_claim_stored_sha256,
            "canonical_model_path": str(canonical),
            "model_sha256": model_semantic_sha256(model),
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
            "repeated_model_sha256": repeated_model_sha256,
            "sklearn_reference_probabilities": list(sklearn_reference),
            "sklearn_reference_sha256": canonical_hash(list(sklearn_reference)),
            "sklearn_oracle_train_rowset_sha256": canonical_hash(parity_oracle.train_game_pks),
        },
        artifact_documents={"canonical_model": model, "holdout_rows": holdout_document},
    )
    return 0


def verify_parity(root: Path, output: Path, evaluation_path: Path) -> int:
    context = _require_context()
    _require_authority_available(context)
    evaluated = _receipt_from(evaluation_path, "EVALUATED")
    _validate_context_binding(evaluated, context)
    _require_root_authority(evaluated, root, "evaluation")
    _require_active_authority(context)
    _require_sha256(evaluated.payload.get("model_sha256"), "evaluation model_sha256")
    _require_sha256(
        evaluated.payload.get("sklearn_oracle_train_rowset_sha256"),
        "sklearn oracle train rowset sha256",
    )
    model, model_digests = _receipt_blob(evaluation_path, "canonical_model", role="model")
    if model_digests.canonical_sha256 != evaluated.payload.get("canonical_model_artifact_sha256"):
        raise ArtifactError("canonical model artifact is invalid")
    if model_semantic_sha256(model) != evaluated.payload.get("model_sha256"):
        raise ArtifactError("canonical model does not match evaluation receipt")
    runtime = RuntimeModel.from_document(model)
    rows_document, rows_digests = _receipt_blob(evaluation_path, "holdout_rows")
    if rows_digests.canonical_sha256 != evaluated.payload.get("holdout_rows_artifact_sha256"):
        raise ArtifactError("holdout rows artifact is invalid")
    rows = _holdout_rows_document(rows_document, str(evaluated.payload["holdout_rows_sha256"]))
    if canonical_hash(tuple(row["game_pk"] for row in rows)) != evaluated.payload.get(
        "holdout_rowset_sha256"
    ):
        raise ArtifactError("holdout parity rows do not match evaluation receipt")
    stored_reference = evaluated.payload.get("sklearn_reference_probabilities")
    if (
        not isinstance(stored_reference, list)
        or canonical_hash(stored_reference) != evaluated.payload.get("sklearn_reference_sha256")
        or not all(isinstance(value, float) for value in stored_reference)
    ):
        raise ArtifactError("evaluation lacks a valid sklearn probability reference")
    reference = [runtime.predict_home_probability(row["values"]) for row in rows]
    direct = [float(value) for value in stored_reference]
    gate = parity_gate(reference, direct)
    if not gate.accepted:
        return _terminal(
            output,
            "REJECTED",
            "PARITY_FAILED",
            evaluated.sha256,
        )
    _receipt(
        output,
        "PARITY_VERIFIED",
        evaluated.sha256,
        {
            "evaluation_sha256": evaluated.sha256,
            "artifact_root": str(root.resolve()),
            "authority_sha256": evaluated.payload["authority_sha256"],
            "authority_selection_registration_stored_sha256": evaluated.payload[
                "authority_selection_registration_stored_sha256"
            ],
            "authority_open_claim_stored_sha256": evaluated.payload[
                "authority_open_claim_stored_sha256"
            ],
            "authority_attempt_claim_stored_sha256": evaluated.payload[
                "authority_attempt_claim_stored_sha256"
            ],
            "dataset_sha256": evaluated.payload["dataset_sha256"],
            "candidate_lock_receipt_sha256": evaluated.payload["candidate_lock_receipt_sha256"],
            "holdout_open_receipt_sha256": evaluated.payload["holdout_open_receipt_sha256"],
            "count": len(rows),
            "sklearn_oracle_train_rowset_sha256": evaluated.payload[
                "sklearn_oracle_train_rowset_sha256"
            ],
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
    context = _require_context()
    _require_authority_available(context)
    parity = _receipt_from(parity_path, "PARITY_VERIFIED")
    evaluated = _receipt_from(evaluation_path, "EVALUATED")
    _validate_context_binding(parity, context)
    _validate_context_binding(evaluated, context)
    if parity.predecessor_sha256 != evaluated.sha256:
        raise PredecessorMismatchError("PREDECESSOR_MISMATCH")
    _require_root_authority(evaluated, root, "evaluation")
    _require_root_authority(parity, root, "parity")
    try:
        _require_active_authority(context)
    except ArtifactError as error:
        raise ArtifactError("AUTHORITY_PROMOTION_BINDING_DENIED") from error
    if parity.payload.get("authority_sha256") != evaluated.payload.get("authority_sha256"):
        raise ArtifactError("parity authority does not match evaluation authority")
    required = {
        "selection_sha256",
        "dataset_sha256",
        "candidate_lock_receipt_sha256",
        "holdout_open_receipt_sha256",
        "artifact_root",
        "authority_sha256",
        "authority_selection_registration_stored_sha256",
        "authority_open_claim_stored_sha256",
        "authority_attempt_claim_stored_sha256",
        "canonical_model_path",
        "model_sha256",
        "canonical_model_artifact_sha256",
        "holdout_rows_sha256",
        "holdout_rows_artifact_sha256",
        "holdout_rowset_sha256",
        "holdout_label_sha256",
        "baseline_sha256",
        "sklearn_oracle_train_rowset_sha256",
    }
    if not required.issubset(evaluated.payload):
        raise ArtifactError("evaluation receipt lacks required predecessor gates")
    for field in (
        "evaluation_sha256",
        "artifact_root",
        "authority_sha256",
        "dataset_sha256",
        "candidate_lock_receipt_sha256",
        "holdout_open_receipt_sha256",
        "model_sha256",
        "canonical_model_artifact_sha256",
        "holdout_rows_artifact_sha256",
        "holdout_rowset_sha256",
        "holdout_label_sha256",
        "baseline_sha256",
        "sklearn_oracle_train_rowset_sha256",
        "authority_selection_registration_stored_sha256",
        "authority_open_claim_stored_sha256",
        "authority_attempt_claim_stored_sha256",
    ):
        expected = evaluated.sha256 if field == "evaluation_sha256" else evaluated.payload[field]
        if parity.payload.get(field) != expected:
            raise ArtifactError("parity gate payload is inconsistent")
    _require_sha256(evaluated.payload["model_sha256"], "evaluation model_sha256")
    model, model_digests = _receipt_blob(evaluation_path, "canonical_model", role="model")
    if model_digests.canonical_sha256 != evaluated.payload.get("canonical_model_artifact_sha256"):
        raise ArtifactError("promotion model artifact is invalid")
    if model_semantic_sha256(model) != evaluated.payload["model_sha256"]:
        raise ArtifactError("promotion model does not match evaluation receipt")
    RuntimeModel.from_document(model)
    lineage = context.authority.get_lineage_state(context.contract_id, context.lineage_id)
    if lineage.status is AuthorityStatus.UNAVAILABLE:
        _authority_failure(lineage.status, "AUTHORITY_GO_LINEAGE_INCOMPLETE")
    if (
        lineage.status is not AuthorityStatus.EXISTS_SAME
        or lineage.lineage_state is None
        or lineage.lineage_state.selection is None
        or lineage.lineage_state.selection.model_canonical_sha256
        != DigestSet.for_json(model, semantic_document=model).canonical_sha256
    ):
        raise ArtifactError("AUTHORITY_GO_LINEAGE_INCOMPLETE")
    state = lineage.lineage_state
    assert state.selection is not None
    registration_stored_sha256 = evaluated.payload.get(
        "authority_selection_registration_stored_sha256"
    )
    _require_sha256(registration_stored_sha256, "authority selection registration sha256")
    if registration_stored_sha256 != DigestSet.for_json(state.selection.__dict__).stored_sha256:
        raise ArtifactError("AUTHORITY_PROMOTION_BINDING_DENIED")
    open_claim_stored_sha256 = evaluated.payload.get("authority_open_claim_stored_sha256")
    attempt_claim_stored_sha256 = evaluated.payload.get("authority_attempt_claim_stored_sha256")
    _require_sha256(open_claim_stored_sha256, "authority open claim sha256")
    _require_sha256(attempt_claim_stored_sha256, "authority attempt claim sha256")
    if (
        state.open_claim is None
        or state.attempt_claim is None
        or open_claim_stored_sha256 != DigestSet.for_json(state.open_claim.__dict__).stored_sha256
        or attempt_claim_stored_sha256
        != DigestSet.for_json(state.attempt_claim.__dict__).stored_sha256
        or state.open_claim
        != OpenClaim(context.contract_id, context.lineage_id, registration_stored_sha256)
        or state.attempt_claim
        != AttemptClaim(
            context.contract_id,
            context.lineage_id,
            "attempt-" + str(evaluated.payload["holdout_open_receipt_sha256"])[:32],
            open_claim_stored_sha256,
        )
    ):
        raise ArtifactError("AUTHORITY_PROMOTION_BINDING_DENIED")
    candidate_lock_receipt_sha256 = evaluated.payload.get("candidate_lock_receipt_sha256")
    holdout_open_receipt_sha256 = evaluated.payload.get("holdout_open_receipt_sha256")
    _require_sha256(candidate_lock_receipt_sha256, "candidate lock receipt sha256")
    _require_sha256(holdout_open_receipt_sha256, "holdout open receipt sha256")
    bundle = PromotedBundle.build(
        model,
        source_commit=context.source_commit,
        package_version="0.1.0",
        config_sha256=context.config_sha256,
        feature_schema_sha256=canonical_hash(list(TEAM_FEATURES)),
        candidate_policy_sha256=state.selection.candidate_policy_canonical_sha256,
        dataset_receipt_sha256=str(evaluated.payload["dataset_sha256"]),
        candidate_lock_receipt_sha256=str(candidate_lock_receipt_sha256),
        selection_receipt_sha256=str(evaluated.payload["selection_sha256"]),
        holdout_open_receipt_sha256=str(holdout_open_receipt_sha256),
        evaluation_receipt_sha256=evaluated.sha256,
        parity_receipt_sha256=parity.sha256,
    )
    body = {
        "schema": "mlb_predictor.promoted.v1",
        "selection_sha256": evaluated.payload["selection_sha256"],
        "artifact_root": str(root.resolve()),
        "authority_sha256": evaluated.payload["authority_sha256"],
        "authority_selection_registration_stored_sha256": evaluated.payload[
            "authority_selection_registration_stored_sha256"
        ],
        "model_sha256": evaluated.payload["model_sha256"],
        "model_artifact_sha256": evaluated.payload["canonical_model_artifact_sha256"],
        "dataset_sha256": evaluated.payload["dataset_sha256"],
        "holdout_rows_sha256": evaluated.payload["holdout_rows_sha256"],
        "holdout_rowset_sha256": evaluated.payload["holdout_rowset_sha256"],
        "holdout_label_sha256": evaluated.payload["holdout_label_sha256"],
        "baseline_sha256": evaluated.payload["baseline_sha256"],
        "parity_sha256": parity.sha256,
    }
    _receipt(
        output,
        "PROMOTED",
        parity.sha256,
        body,
        artifact_documents={"model": model, "manifest": bundle.manifest},
    )
    return 0


def _fetch(
    seasons: Iterable[int],
    root: Path,
    capability: HoldoutCapability | None = None,
    *,
    client: MlbStatsClient | None = None,
):
    ingestor = HistoricalScheduleIngestor(
        MlbStatsClient() if client is None else client,
        observation_store=AppendOnlyObservationStore(root / "evidence"),
    )
    return ingestor.seasons(seasons, holdout_capability=capability)


def _holdout_recovery_status(recovery) -> str:
    """Classify durable physical-attempt evidence without inferring a response."""
    if recovery.state is PublicationState.ABSENT:
        return "retry"
    if recovery.state is not PublicationState.BLOB_ONLY:
        return "unknown"
    started: list[Mapping[str, object]] = []
    finished: list[Mapping[str, object]] = []
    for path in recovery.blob_paths:
        document = read_json(path)
        schema = document.get("schema")
        if schema != "mlb_predictor.holdout-attempt-event.v2":
            if isinstance(schema, str) and schema.startswith(
                "mlb_predictor.holdout-attempt-event."
            ):
                return "unknown"
            continue
        if document.get("event") == "started":
            started.append(document)
        elif document.get("event") == "finished":
            finished.append(document)
        else:
            return "unknown"
    if not started and not finished:
        return "retry"
    if len(started) != 1 or len(finished) != 1:
        return "unknown"
    started_event, finished_event = started[0], finished[0]
    started_fields = {
        "schema",
        "event",
        "endpoint",
        "request_hash",
        "logical_request_id",
        "url_sha256",
        "base_url_sha256",
        "retry_policy_sha256",
        "client_version",
        "attempt",
        "timeout",
        "started_at",
    }
    finished_fields = started_fields | {
        "finished_at",
        "outcome",
        "status",
        "error_type",
        "response_sha256",
        "response_size",
        "retry_delay_seconds",
        "retry_reason",
    }
    if set(started_event) != started_fields or set(finished_event) != finished_fields:
        return "unknown"
    binding_fields = started_fields - {"schema", "event"}
    if (
        any(started_event[field] != finished_event[field] for field in binding_fields)
        or not all(
            isinstance(started_event[field], str) and started_event[field]
            for field in (
                "endpoint",
                "request_hash",
                "logical_request_id",
                "url_sha256",
                "base_url_sha256",
                "retry_policy_sha256",
                "client_version",
                "started_at",
            )
        )
        or started_event["logical_request_id"] != started_event["request_hash"]
        or any(
            len(str(started_event[field])) != 64
            for field in (
                "request_hash",
                "url_sha256",
                "base_url_sha256",
                "retry_policy_sha256",
            )
        )
    ):
        return "unknown"
    try:
        datetime.fromisoformat(str(started_event["started_at"]))
        datetime.fromisoformat(str(finished_event["finished_at"]))
    except ValueError:
        return "unknown"
    if (
        not isinstance(started_event["attempt"], int)
        or isinstance(started_event["attempt"], bool)
        or started_event["attempt"] != 0
        or not isinstance(started_event["timeout"], (int, float))
        or isinstance(started_event["timeout"], bool)
        or started_event["timeout"] <= 0
        or not isinstance(finished_event["finished_at"], str)
        or not finished_event["finished_at"]
        or finished_event["outcome"]
        not in {
            "transport_error",
            "http_error",
            "invalid_transport_response",
            "invalid_response_body",
        }
        or finished_event["response_sha256"] is not None
        or finished_event["response_size"] is not None
        or finished_event["retry_delay_seconds"] is not None
        or finished_event["retry_reason"] is not None
    ):
        return "unknown"
    outcome = finished_event["outcome"]
    status = finished_event["status"]
    error_type = finished_event["error_type"]
    if outcome in {"transport_error", "invalid_transport_response"}:
        valid = status is None and isinstance(error_type, str) and bool(error_type)
    elif outcome == "invalid_response_body":
        valid = (
            isinstance(status, int)
            and not isinstance(status, bool)
            and 200 <= status < 300
            and isinstance(error_type, str)
            and bool(error_type)
        )
    else:
        valid = (
            isinstance(status, int)
            and not isinstance(status, bool)
            and status >= 300
            and error_type is None
        )
    return "failed" if valid else "unknown"


def _validate_games(games: Iterable[Any], seasons: Iterable[int]) -> None:
    values = tuple(games)
    expected = set(seasons)
    if {g.season for g in values} != expected or any(
        not g.observation_ids or not g.request_hashes for g in values
    ):
        raise HistoricalCoverageError(
            "final decided schedule coverage or append-only evidence is incomplete"
        )


def _receipt_blob(
    path: Path, key: str, *, role: str = "content"
) -> tuple[dict[str, Any], DigestSet]:
    """Load lifecycle inputs only from descriptors committed with their receipt."""
    return read_committed_blob(path.parent, path.name, key, role=role)


def _rows(dataset_path: Path, built: Receipt) -> list[dict[str, Any]]:
    doc, digests = _receipt_blob(dataset_path, "team_rows")
    rows = doc.get("rows")
    if (
        not isinstance(rows, list)
        or doc.get("sha256") != canonical_hash(rows)
        or canonical_hash(rows) != built.payload.get("rows_sha256")
        or digests.canonical_sha256 != built.payload.get("rows_artifact_sha256")
        or len(rows) != built.payload.get("row_count")
        or any(not isinstance(row, Mapping) for row in rows)
    ):
        raise ArtifactError("TEAM rows artifact is invalid")
    return [dict(row) for row in rows]


def _replay_holdout_response(recovery, attempt_sha256: str):
    """Return only a response bound to one successful physical attempt."""
    if recovery.state is not PublicationState.BLOB_ONLY:
        return None
    successful_event = _successful_attempt_event(recovery)
    if successful_event is None:
        return None
    responses = [
        document
        for path in recovery.blob_paths
        for document in (read_json(path),)
        if document.get("schema") == "mlb_predictor.holdout-attempt-response.v1"
    ]
    if len(responses) != 1:
        return None
    response = responses[0]
    games = response.get("games")
    if (
        response.get("attempt_receipt_sha256") != attempt_sha256
        or response.get("response_sha256") != successful_event["response_sha256"]
        or response.get("response_size") != successful_event["response_size"]
        or not isinstance(games, list)
        or any(not isinstance(game, Mapping) for game in games)
        or response.get("games_sha256") != canonical_hash(games)
    ):
        return None
    return _games_from_document(
        {"games": games, "sha256": canonical_hash(games)},
        "durable holdout response",
    )


def _successful_attempt_event(recovery) -> Mapping[str, object] | None:
    started: list[Mapping[str, object]] = []
    finished: list[Mapping[str, object]] = []
    for path in recovery.blob_paths:
        document = read_json(path)
        if document.get("schema") != "mlb_predictor.holdout-attempt-event.v2":
            continue
        if document.get("event") == "started":
            started.append(document)
        elif document.get("event") == "finished":
            finished.append(document)
        else:
            return None
    if len(started) != 1 or len(finished) != 1:
        return None
    first, last = started[0], finished[0]
    fields = (
        "endpoint",
        "request_hash",
        "logical_request_id",
        "url_sha256",
        "base_url_sha256",
        "retry_policy_sha256",
        "client_version",
        "attempt",
        "timeout",
        "started_at",
    )
    response_sha256 = last.get("response_sha256")
    response_size = last.get("response_size")
    if (
        any(first.get(field) != last.get(field) for field in fields)
        or first.get("logical_request_id") != first.get("request_hash")
        or last.get("outcome") != "success"
        or not isinstance(response_sha256, str)
        or len(response_sha256) != 64
        or not isinstance(response_size, int)
        or isinstance(response_size, bool)
        or response_size < 0
    ):
        return None
    return last


def _games_from_document(document: Mapping[str, object], name: str):
    from datetime import datetime

    from ..data.historical import HistoricalGame

    games = document.get("games")
    if (
        not isinstance(games, list)
        or document.get("sha256") != canonical_hash(games)
        or any(not isinstance(game, Mapping) for game in games)
    ):
        raise ArtifactError(f"{name} artifact is invalid")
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
        raise ArtifactError(f"{name} artifact is malformed") from error


def _load_games(dataset_path: Path, built: Receipt):
    from ..data.historical import HistoricalGame

    doc, digests = _receipt_blob(dataset_path, "canonical_games")
    if digests.canonical_sha256 != built.payload.get("games_artifact_sha256"):
        raise ArtifactError("canonical games artifact is invalid")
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
    training_contract_sha256 = canonical_hash(
        {
            "candidate": candidate.as_lock_value(),
            "dataset_receipt_sha256": built.sha256,
            "feature_names": list(TEAM_FEATURES),
            "game_types": ["R", "F", "D", "L", "W"],
            "refit_rowset_sha256": canonical_hash(pks),
        }
    )
    return model_document(
        feature_names=TEAM_FEATURES,
        imputation_values=imp,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        coefficients=estimator.coef_[0],
        intercept=float(estimator.intercept_[0]),
        training_contract_sha256=training_contract_sha256,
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


def _authority_proof(context: LifecycleContext, selection_sha256: str) -> str:
    return canonical_hash(
        {
            "run_id": context.run_id,
            "source_commit": context.source_commit,
            "contract_id": context.contract_id,
            "lineage_id": context.lineage_id,
            "selection_sha256": selection_sha256,
        }
    )


def _labels(rows):
    return tuple(int(r["home_win"]) for r in sorted(rows, key=lambda r: int(r["game_pk"])))


def _baseline(rows):
    return float(np.mean(_labels(rows)))


def _write_exact_json(path: str | Path, document: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists():
        existing = read_json(target)
        if canonical_json_bytes(existing) != canonical_json_bytes(document):
            raise ArtifactError(f"immutable artifact already exists: {target}")
        return
    write_new_json(target, document)


def _receipt_document(path, state, predecessor, payload) -> dict[str, Any]:
    context = _ACTIVE_CONTEXT.get()
    bound_payload = dict(payload)
    if context is not None:
        bound_payload.update(
            {
                "run_id": context.run_id,
                "source_commit": context.source_commit,
                "config_sha256": context.config_sha256,
                "contract_id": context.contract_id,
                "authority_uri": context.authority_uri,
                "predecessor_digest": predecessor,
                "root_identity": str(Path(path).parent.resolve()),
            }
        )
    return Receipt.create(
        state=state, predecessor_sha256=predecessor, payload=bound_payload
    ).document()


def _receipt(path, state, predecessor, payload, *, artifact_documents=None):
    context = _ACTIVE_CONTEXT.get()
    document = _receipt_document(path, state, predecessor, payload)
    operation_id = None if context is None else f"{context.run_id}-{state}"
    if operation_id is not None:
        recovery = recover_publication(
            Path(path).parent, Path(path).name, operation_id=operation_id
        )
        if recovery.state is PublicationState.CORRUPT:
            raise ArtifactError(f"incomplete receipt publication: {recovery.detail}")
        if recovery.state is PublicationState.TEMP_ONLY:
            expected_staging_names = {f"receipt-{Path(path).name}"}
            documents = [document, *(artifact_documents or {}).values()]
            expected_staging_names.update(
                name
                for artifact_document in documents
                for digest in (DigestSet.for_json(artifact_document).stored_sha256,)
                for name in (f"blob-{digest}", f"marker-{digest}")
            )
            staging = Path(path).parent / ".staging" / operation_id
            try:
                actual_staging_names = {entry.name for entry in staging.iterdir()}
            except OSError as error:
                raise ArtifactError("owned staging publication is unreadable") from error
            if not actual_staging_names or not actual_staging_names.issubset(
                expected_staging_names
            ):
                raise ArtifactError("owned staging publication does not match expected artifacts")
        blobs = {
            "receipt": publish_blob(
                Path(path).parent,
                document,
                operation_id=operation_id,
                role="receipt",
                semantic_document=document,
            )
        }
        for name, artifact_document in (artifact_documents or {}).items():
            role = (
                "model"
                if name in {"model", "preholdout_model", "canonical_model"}
                else ("manifest" if name == "manifest" else "content")
            )
            blobs[name] = publish_blob(
                Path(path).parent,
                artifact_document,
                operation_id=operation_id,
                role=role,
                semantic_document=artifact_document if role != "content" else None,
            )
    if operation_id is not None:
        published = publish_receipt(
            Path(path).parent,
            Path(path).name,
            document,
            operation_id=operation_id,
            blobs=blobs,
        )
        wrapper = read_json(published)
        published_document = wrapper.get("document")
        if not isinstance(published_document, Mapping) or canonical_json_bytes(
            published_document
        ) != canonical_json_bytes(document):
            raise ArtifactError("published receipt document does not match lifecycle receipt")
    if context is None:
        _write_exact_json(path, document)


def _committed_receipt_document(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    wrapper_path = target.parent / "receipts" / target.name
    if not wrapper_path.exists():
        if _ACTIVE_CONTEXT.get() is not None:
            raise ArtifactError("lifecycle receipt publication is not committed")
        return read_json(target)
    wrapper = read_json(wrapper_path)
    committed_document = wrapper.get("document")
    if not isinstance(committed_document, Mapping):
        raise ArtifactError("published receipt wrapper is invalid")
    receipt_document, _ = _receipt_blob(target, "receipt", role="receipt")
    if canonical_json_bytes(receipt_document) != canonical_json_bytes(committed_document):
        raise ArtifactError("committed receipt blob does not match wrapper")
    return receipt_document


def _receipt_from(path, state):
    target = Path(path)
    if (
        _ACTIVE_CONTEXT.get() is not None
        and not (target.parent / "receipts" / target.name).exists()
    ):
        raise PredecessorMissingError("PREDECESSOR_MISSING")
    receipt = Receipt.parse(_committed_receipt_document(target))
    if receipt.state != state:
        raise PredecessorMissingError("PREDECESSOR_MISSING")
    context = _ACTIVE_CONTEXT.get()
    if context is not None:
        _validate_context_binding(receipt, context)
    return receipt


_TERMINAL_REASON_CODES = frozenset(
    {
        "ACQUISITION_OUTCOME_UNKNOWN",
        "HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE",
        "HISTORICAL_DUPLICATE_CONFLICT",
        "HISTORICAL_COVERAGE_FAILED",
        "HOLDOUT_ACQUISITION_FAILED",
        "HOLDOUT_PERFORMANCE_FAILED",
        "HOLDOUT_SCHEMA_FAILED",
        "PARITY_FAILED",
        "REPRODUCIBILITY_FAILED",
    }
)


def _terminal(path, state, reason, predecessor=None, evidence: Mapping[str, Any] | None = None):
    if reason not in _TERMINAL_REASON_CODES:
        raise ArtifactError("terminal reason code is not frozen")
    context = _ACTIVE_CONTEXT.get()
    if context is not None:
        lineage = context.authority.get_lineage_state(context.contract_id, context.lineage_id)
        if lineage.status is AuthorityStatus.UNAVAILABLE:
            _authority_failure(lineage.status, "AUTHORITY_UNAVAILABLE")
        lineage_state = lineage.lineage_state
        selection = None if lineage_state is None else lineage_state.selection
        open_claim = None if lineage_state is None else lineage_state.open_claim
        zero = "0" * 64
        tombstone = RejectionTombstone(
            contract_id=context.contract_id,
            lineage_id=context.lineage_id,
            terminal_reason=reason,
            first_knowledge_at=context.knowledge_at,
            registered_at=context.knowledge_at,
            source_commit=context.source_commit,
            selection_receipt_internal_sha256=zero
            if selection is None
            else selection.selection_semantic_sha256,
            selection_receipt_canonical_sha256=zero
            if selection is None
            else selection.selection_canonical_sha256,
            selection_receipt_stored_sha256=zero
            if selection is None
            else selection.selection_stored_sha256,
            holdout_open_receipt_internal_sha256=zero
            if open_claim is None
            else DigestSet.for_json(open_claim.__dict__).canonical_sha256,
            holdout_open_receipt_canonical_sha256=zero
            if open_claim is None
            else DigestSet.for_json(open_claim.__dict__).canonical_sha256,
            holdout_open_receipt_stored_sha256=zero
            if open_claim is None
            else DigestSet.for_json(open_claim.__dict__).stored_sha256,
            holdout_acquired_receipt_internal_sha256=predecessor or zero,
            holdout_acquired_receipt_canonical_sha256=predecessor or zero,
            holdout_acquired_receipt_stored_sha256=predecessor or zero,
            evaluation_receipt_internal_sha256=predecessor or zero,
            evaluation_receipt_canonical_sha256=predecessor or zero,
            evaluation_receipt_stored_sha256=predecessor or zero,
            selected_model_semantic_sha256=zero
            if selection is None
            else selection.model_semantic_sha256,
            selected_model_canonical_sha256=zero
            if selection is None
            else selection.model_canonical_sha256,
            selected_model_stored_sha256=zero
            if selection is None
            else selection.model_stored_sha256,
            evidence_vault_uri=f"synthetic://terminal/{reason.lower()}",
            evidence_inventory_sha256=canonical_hash(dict(evidence or {})),
            import_attestation_sha256=canonical_hash(
                {"predecessor": predecessor, "reason": reason}
            ),
            approver_ids=context.candidate_policy_approver_ids or ("mhal-terminal",),
        )
        result = context.authority.register_rejection_tombstone(tombstone)
        if result.status not in (AuthorityStatus.CREATED, AuthorityStatus.EXISTS_SAME):
            _authority_failure(result.status, "AUTHORITY_TERMINAL_DENIED")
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
