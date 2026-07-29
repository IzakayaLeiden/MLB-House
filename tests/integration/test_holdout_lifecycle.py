from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256

import pytest

from mlb_predictor.data.version import canonical_json, sha256_hex
from mlb_predictor.errors import (
    AuthorityDeniedError,
    AuthorityUnavailableError,
    PredecessorMissingError,
)
from mlb_predictor.mlb.client import (
    FetchResult,
    PhysicalAttemptFinished,
    PhysicalAttemptStarted,
)
from mlb_predictor.modeling import offline
from mlb_predictor.modeling.artifact import (
    ArtifactError,
    DigestSet,
    PublicationState,
    Receipt,
    artifact_sha256,
    canonical_hash,
    canonical_json_bytes,
    publish_blob,
    read_json,
    recover_publication,
    write_new_json,
)
from mlb_predictor.modeling.authority import (
    AttemptClaim,
    AuthorityResult,
    AuthorityStatus,
    LocalMhalFake,
    OpenClaim,
    SelectionRegistration,
)
from mlb_predictor.modeling.candidates import TEAM_FEATURES
from mlb_predictor.modeling.evaluate import Evaluation, parity_gate, reproducibility_gate
from mlb_predictor.modeling.holdout import HoldoutCapability, Lifecycle, LifecycleState
from mlb_predictor.modeling.runtime import PromotedBundle, model_document, model_semantic_sha256


def _selection_registration(context: offline.LifecycleContext) -> SelectionRegistration:
    digest = "a" * 64
    return SelectionRegistration(
        contract_id=context.contract_id,
        lineage_id=context.lineage_id,
        source_commit=context.source_commit,
        config_semantic_sha256=context.config_sha256,
        config_canonical_sha256=context.config_sha256,
        config_stored_sha256=context.config_sha256,
        dataset_semantic_sha256=digest,
        dataset_canonical_sha256=digest,
        dataset_stored_sha256=digest,
        candidate_policy_semantic_sha256=digest,
        candidate_policy_canonical_sha256=digest,
        candidate_policy_stored_sha256=digest,
        selection_semantic_sha256=digest,
        selection_canonical_sha256=digest,
        selection_stored_sha256=digest,
        model_semantic_sha256=digest,
        model_canonical_sha256=digest,
        model_stored_sha256=digest,
        sealed_at=context.sealed_at,
        first_knowledge_at=context.knowledge_at,
        policy_version="v1",
        approver_signatures=context.candidate_policy_approver_ids,
    )


def _stored_registration_sha256(registration: SelectionRegistration) -> str:
    return sha256(canonical_json_bytes(registration.__dict__) + b"\n").hexdigest()


def _stored_claim_sha256(claim: object) -> str:
    return sha256(canonical_json_bytes(claim.__dict__) + b"\n").hexdigest()


def _lifecycle_context(tmp_path) -> offline.LifecycleContext:
    return offline.LifecycleContext(
        run_id="00000000-0000-0000-0000-000000000001",
        source_commit="a" * 40,
        config_sha256="b" * 64,
        contract_id="synthetic-holdout-test",
        authority_uri="synthetic://local-pr1",
        authority=LocalMhalFake(tmp_path / "authority.json"),
        candidate_policy_approver_ids=("synthetic-model-governance",),
        holdout_base_url="http://127.0.0.1:9/api/v1",
    )


def _persist_receipt(
    context: offline.LifecycleContext,
    path,
    state: str,
    predecessor: str | None,
    payload: dict[str, object],
    *,
    artifact_documents: dict[str, object] | None = None,
) -> Receipt:
    with offline.lifecycle_context(context):
        offline._receipt(
            path,
            state,
            predecessor,
            payload,
            artifact_documents=artifact_documents,
        )
    return offline._receipt_from(path, state)


def test_seal_candidates_publishes_explicit_t_only_policy(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    context = _lifecycle_context(tmp_path)
    dataset_path = root / "dataset.json"
    dataset = _persist_receipt(
        context,
        dataset_path,
        "DATASET_BUILT",
        None,
        {"rows_sha256": "c" * 64, "schema_hash": "d" * 64},
    )
    output = root / "candidate-lock.json"

    with offline.lifecycle_context(context):
        assert offline.seal(root, output, dataset_path, context.config_sha256) == 0

    sealed = offline._receipt_from(output, "CANDIDATES_SEALED")
    policy = read_json(root / "candidate-policy.json")
    assert sealed.predecessor_sha256 == dataset.sha256
    assert policy["allowed_bundles"] == ["T"]
    assert policy["approver_ids"] == ["synthetic-model-governance"]
    assert policy["candidate_count"] == 12
    assert policy["excluded_bundles"] == {
        "TC": "REQUIRED_POINT_IN_TIME_FEATURE_LINEAGE_UNAVAILABLE",
        "TCS": "REQUIRED_POINT_IN_TIME_FEATURE_LINEAGE_UNAVAILABLE",
        "TS": "REQUIRED_POINT_IN_TIME_FEATURE_LINEAGE_UNAVAILABLE",
    }
    assert [candidate["bundle"] for candidate in sealed.payload["candidates"]] == ["T"] * 12
    config_binding, config_digests = offline._receipt_blob(output, "config_binding")
    assert config_binding == {"config_sha256": context.config_sha256}
    assert sealed.payload["config_canonical_sha256"] == config_digests.canonical_sha256
    assert sealed.payload["config_stored_sha256"] == config_digests.stored_sha256


def test_committed_blob_descriptor_outlives_mutable_compatibility_side_file(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    context = _lifecycle_context(tmp_path)
    receipt_path = root / "dataset.json"
    committed_rows = {"rows": [], "sha256": canonical_hash([])}

    with offline.lifecycle_context(context):
        offline._receipt(
            receipt_path,
            "DATASET_BUILT",
            None,
            {},
            artifact_documents={"team_rows": committed_rows},
        )
    write_new_json(root / "team-rows.json", {"rows": ["uncommitted"]})

    recovered = recover_publication(
        root, "dataset.json", operation_id=f"{context.run_id}-DATASET_BUILT"
    )
    document, _ = offline._receipt_blob(receipt_path, "team_rows")

    assert recovered.state is PublicationState.COMMITTED
    assert document == committed_rows


def test_sklearn_parity_oracle_fits_independently_from_runtime_model():
    train = [
        {"game_pk": 1, "home_win": 0, "values": (0.0, float("nan"))},
        {"game_pk": 2, "home_win": 1, "values": (1.0, 1.0)},
        {"game_pk": 3, "home_win": 0, "values": (0.2, 0.0)},
        {"game_pk": 4, "home_win": 1, "values": (0.8, 1.2)},
    ]
    valid = [
        {"game_pk": 10, "home_win": 1, "values": (0.7, float("nan"))},
        {"game_pk": 11, "home_win": 0, "values": (0.1, 0.1)},
    ]

    oracle = offline.SklearnPipelineParityOracle.fit(train, 1.0)
    probabilities = oracle.predict(valid)

    assert oracle.train_game_pks == (1, 2, 3, 4)
    assert len(probabilities) == 2
    assert all(0.0 < value < 1.0 for value in probabilities)


def test_phase0_duplicate_conflict_is_terminal_and_creates_no_downstream_artifacts(
    tmp_path, monkeypatch
):
    output = tmp_path / "availability-audit.json"
    fetches: list[tuple[str, dict[str, str]]] = []

    class DuplicateScheduleClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def fetch(self, endpoint: str, params: dict[str, str]) -> FetchResult:
            fetches.append((endpoint, params))
            original = {
                "gamePk": 123,
                "gameDate": "2014-07-23T23:10:00+00:00",
                "season": "2014",
                "gameType": "R",
                "status": {
                    "abstractGameState": "Final",
                    "detailedState": "Final",
                    "codedGameState": "F",
                    "completedAt": "2014-07-24T02:10:00+00:00",
                },
                "teams": {
                    "away": {"team": {"id": 112, "name": "Chicago Cubs"}},
                    "home": {"team": {"id": 134, "name": "Pittsburgh Pirates"}},
                },
                "linescore": {"teams": {"away": {"runs": 3}, "home": {"runs": 4}}},
            }
            conflicting = {
                **original,
                "gameDate": "2014-07-24T18:10:00+00:00",
                "status": {
                    **original["status"],
                    "completedAt": "2014-07-24T21:10:00+00:00",
                },
                "teams": {
                    "away": {"team": {"id": 112, "name": "Chicago Cubs"}},
                    "home": {"team": {"id": 134, "name": "Pittsburgh Pirates"}},
                },
                "linescore": {"teams": {"away": {"runs": 5}, "home": {"runs": 4}}},
            }
            payload = {"dates": [{"games": [original, conflicting]}]}
            return FetchResult(
                endpoint=endpoint,
                params=params,
                request_hash=sha256_hex({"endpoint": endpoint, "params": params}),
                status=200,
                headers={},
                fetched_at=datetime(2014, 7, 24, tzinfo=UTC),
                body=canonical_json(payload),
                payload=payload,
            )

    def unexpected_validation(_games, _seasons):
        raise AssertionError("duplicate conflict must stop before downstream validation")

    fetch_errors: list[str] = []
    real_fetch = offline._fetch

    def traced_fetch(seasons, root, capability=None, *, client=None):
        try:
            return real_fetch(seasons, root, capability, client=client)
        except ValueError as error:
            fetch_errors.append(str(error))
            raise

    monkeypatch.setattr(offline, "MlbStatsClient", DuplicateScheduleClient)
    monkeypatch.setattr(offline, "_validate_games", unexpected_validation)
    monkeypatch.setattr(offline, "_fetch", traced_fetch)

    context = _lifecycle_context(tmp_path)
    with offline.lifecycle_context(context):
        assert offline.audit(tmp_path, output) == 1
    assert fetch_errors == ["conflicting duplicate gamePk: 123"]

    receipt = offline._receipt_from(output, "NO_GO")
    assert fetches == [
        (
            "schedule",
            {
                "sportId": "1",
                "startDate": "2014-01-01",
                "endDate": "2014-12-31",
                "gameType": "R,F,D,L,W",
                "hydrate": "linescore",
            },
        )
    ]
    assert receipt.payload["decision"] == "NO_GO"
    assert receipt.payload["reason"] == "HISTORICAL_DUPLICATE_CONFLICT"
    assert all(
        not artifact.exists()
        for name, artifact in offline.paths(tmp_path).items()
        if name != "availability-audit.json"
    )


def test_audit_rejects_missing_transport_configuration_before_terminal_receipt(tmp_path):
    context = replace(_lifecycle_context(tmp_path), holdout_base_url=None)

    with (
        offline.lifecycle_context(context),
        pytest.raises(ArtifactError, match="HISTORICAL_CLIENT_CONFIGURATION_REQUIRED"),
    ):
        offline.audit(tmp_path, tmp_path / "availability-audit.json")

    assert not (tmp_path / "availability-audit.json").exists()


def test_audit_rejects_unavailable_authority_before_historical_transport(tmp_path, monkeypatch):
    fetches: list[object] = []
    context = replace(
        _lifecycle_context(tmp_path),
        authority=LocalMhalFake(tmp_path / "unavailable-authority.json", available=False),
    )
    monkeypatch.setattr(offline, "_fetch", lambda *_args, **_kwargs: fetches.append(object()))

    with (
        offline.lifecycle_context(context),
        pytest.raises(AuthorityUnavailableError, match="AUTHORITY_UNAVAILABLE"),
    ):
        offline.audit(tmp_path, tmp_path / "availability-audit.json")

    assert fetches == []
    assert not (tmp_path / "availability-audit.json").exists()


def test_audit_propagates_evidence_store_failures(tmp_path, monkeypatch):
    def fail_storage(_seasons, _root, _capability=None, *, client=None):
        del client
        raise ArtifactError("evidence store integrity failed")

    monkeypatch.setattr(offline, "_fetch", fail_storage)
    with (
        offline.lifecycle_context(_lifecycle_context(tmp_path)),
        pytest.raises(ArtifactError, match="evidence store integrity failed"),
    ):
        offline.audit(tmp_path, tmp_path / "availability-audit.json")

    assert not (tmp_path / "availability-audit.json").exists()


def selected_lifecycle() -> Lifecycle:
    return Lifecycle.sealed({"candidate": "baseline"}).select({"selected": "baseline"})


def test_open_holdout_is_one_way_and_reverse_transition_is_rejected():
    opened, _ = selected_lifecycle().open_holdout({"release": "2025"})

    with pytest.raises(ArtifactError, match="invalid lifecycle transition"):
        opened.select({"selected": "other"})
    with pytest.raises(ArtifactError, match="invalid lifecycle transition"):
        opened.open_holdout({"release": "again"})


def test_acquisition_rejects_forged_or_wrong_season_capability():
    opened, capability = selected_lifecycle().open_holdout({"release": "2025"})
    attempted = opened.attempt_acquisition(capability, {"resource": "raw"})

    with pytest.raises(ArtifactError, match="invalid holdout capability"):
        attempted.record_acquisition(HoldoutCapability("not-the-open-receipt"), {"resource": "raw"})
    with pytest.raises(ArtifactError, match="invalid holdout capability"):
        attempted.record_acquisition(
            HoldoutCapability(capability.receipt_sha256, season=2024), {"resource": "raw"}
        )


def test_opened_holdout_can_fail_terminally_and_cannot_resume():
    opened, _ = selected_lifecycle().open_holdout({"release": "2025"})
    rejected = opened.reject("ACQUISITION_FAILED", {"resource": "api:schedule"})

    assert rejected.state is LifecycleState.REJECTED
    assert rejected.receipt.payload["reason"] == "ACQUISITION_FAILED"
    with pytest.raises(ArtifactError, match="rejected lifecycle is terminal"):
        rejected.evaluate({"metrics": {}})
    with pytest.raises(ArtifactError, match="terminal lifecycle cannot be rejected"):
        rejected.reject("RETRY")


def test_terminal_holdout_rejection_retains_evaluation_evidence(tmp_path):
    output = tmp_path / "evaluation.json"
    predecessor = "a" * 64
    evidence = {
        "model_log_loss": 0.71,
        "baseline_log_loss": 0.70,
        "performance_criterion": "model_log_loss <= baseline_log_loss * relative_threshold",
        "relative_threshold": 0.99,
        "reproducibility_delta": 0.000002,
        "reproducibility_tolerance": 0.000001,
    }

    assert (
        offline._terminal(output, "REJECTED", "HOLDOUT_PERFORMANCE_FAILED", predecessor, evidence)
        == 1
    )

    rejected = offline._receipt_from(output, "REJECTED")
    assert rejected.predecessor_sha256 == predecessor
    assert rejected.payload["decision"] == "REJECTED"
    assert rejected.payload["reason"] == "HOLDOUT_PERFORMANCE_FAILED"
    assert rejected.payload["evidence"] == evidence
    with pytest.raises(PredecessorMissingError, match="PREDECESSOR_MISSING"):
        offline._receipt_from(output, "EVALUATED")


def test_successful_file_backed_acquisition_uses_canonical_lifecycle_state(tmp_path):
    opened, capability = selected_lifecycle().open_holdout({"release": "2025"})
    attempted = opened.attempt_acquisition(capability, {"artifact_root": str(tmp_path)})
    acquired = attempted.record_acquisition(capability, {"resource": "api:schedule"})
    path = tmp_path / "holdout-acquired.json"
    write_new_json(path, acquired.receipt.document())

    persisted = offline._receipt_from(path, "HOLDOUT_ACQUIRED")
    assert Lifecycle.from_receipt(persisted.document()).evaluate({"metrics": {}}).state is (
        LifecycleState.EVALUATED
    )


def test_reproducibility_rejects_equal_loss_with_different_probability_vectors():
    first = Evaluation((1,), (1,), (0.8,), 0.5, 0.2, 0.3)
    second = Evaluation((1,), (1,), (0.7,), 0.5, 0.2, 0.3)

    gate = reproducibility_gate(
        first, second, first_model_sha256="a" * 64, second_model_sha256="a" * 64
    )

    assert gate.accepted is False
    assert gate.reason == "HOLDOUT_REPRODUCIBILITY_FAILED"


def test_parity_rejects_empty_vectors_and_malformed_holdout_rows(tmp_path):
    assert parity_gate((), ()).reason == "MODEL_PARITY_EMPTY"
    rows = tmp_path / "holdout-rows.json"
    malformed = [{"game_pk": 1, "values": "bad"}]
    write_new_json(rows, {"rows": malformed, "sha256": canonical_hash(malformed)})

    with pytest.raises(ArtifactError, match="numeric sequence"):
        offline._holdout_rows(rows)


def test_relocated_selection_cannot_open_holdout(tmp_path):
    context = _lifecycle_context(tmp_path)
    origin = tmp_path / "origin"
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    selection_path = relocated / "selection.json"
    _persist_receipt(
        context,
        selection_path,
        "SELECTED",
        "a" * 64,
        {
            "artifact_root": str(origin.resolve()),
            "authority_selection_sha256": "c" * 64,
        },
    )

    with (
        offline.lifecycle_context(context),
        pytest.raises(ArtifactError, match="different artifact root"),
    ):
        offline.open_holdout(relocated / "holdout-open.json", selection_path)


def test_failed_acquisition_cannot_retry_with_an_alternate_output_before_fetch(
    tmp_path, monkeypatch
):
    root = tmp_path / "root"
    root.mkdir()
    context = _lifecycle_context(tmp_path)
    dataset_path = root / "dataset.json"
    dataset = _persist_receipt(context, dataset_path, "DATASET_BUILT", None, {})
    registration = _selection_registration(context)
    registration_stored_sha256 = _stored_registration_sha256(registration)
    selection_path = root / "selection.json"
    selection = _persist_receipt(
        context,
        selection_path,
        "SELECTED",
        dataset.sha256,
        {
            "artifact_root": str(root.resolve()),
            "dataset_sha256": dataset.sha256,
            "authority_sha256": canonical_hash(
                {"artifact_root": str(root.resolve()), "dataset_sha256": dataset.sha256}
            ),
            "model_sha256": "a" * 64,
            "model_artifact_sha256": "b" * 64,
            "authority_selection_sha256": "c" * 64,
            "authority_selection_registration_stored_sha256": registration_stored_sha256,
        },
    )
    opened_path = root / "holdout-open.json"
    _persist_receipt(
        context,
        opened_path,
        "HOLDOUT_OPENED",
        selection.sha256,
        {},
    )
    context.authority.register_selection(registration)
    context.authority.claim_open(
        OpenClaim(context.contract_id, context.lineage_id, registration_stored_sha256)
    )

    fetches = 0

    def failed_fetch(*_args, **_kwargs):
        nonlocal fetches
        fetches += 1
        raise offline.MlbClientError("unavailable")

    monkeypatch.setattr(offline, "_rows", lambda _path, _built: [])
    monkeypatch.setattr(
        offline,
        "_registered_selection_sha256",
        lambda _context, _path, _selected: registration_stored_sha256,
    )
    monkeypatch.setattr(offline, "_fetch", failed_fetch)
    with offline.lifecycle_context(context):
        assert (
            offline.evaluate_holdout(
                root, root / "first.json", opened_path, selection_path, dataset_path
            )
            == 1
        )
        with pytest.raises(AuthorityDeniedError, match="AUTHORITY_TERMINAL_DENIED"):
            offline.evaluate_holdout(
                root, root / "alternate.json", opened_path, selection_path, dataset_path
            )
    assert fetches == 1


def test_denied_attempt_claim_prevents_intent_publication_and_network(tmp_path, monkeypatch):
    root = tmp_path / "denied"
    root.mkdir()
    base_context = _lifecycle_context(tmp_path)
    dataset_path = root / "dataset.json"
    dataset = _persist_receipt(base_context, dataset_path, "DATASET_BUILT", None, {})
    registration = _selection_registration(base_context)
    registration_stored_sha256 = _stored_registration_sha256(registration)
    selection_path = root / "selection.json"
    selection = _persist_receipt(
        base_context,
        selection_path,
        "SELECTED",
        dataset.sha256,
        {
            "artifact_root": str(root.resolve()),
            "dataset_sha256": dataset.sha256,
            "authority_sha256": canonical_hash(
                {"artifact_root": str(root.resolve()), "dataset_sha256": dataset.sha256}
            ),
            "model_sha256": "a" * 64,
            "model_artifact_sha256": "b" * 64,
        },
    )
    opened_path = root / "holdout-open.json"
    _persist_receipt(base_context, opened_path, "HOLDOUT_OPENED", selection.sha256, {})
    assert base_context.authority.register_selection(registration).status is AuthorityStatus.CREATED
    assert (
        base_context.authority.claim_open(
            OpenClaim(base_context.contract_id, base_context.lineage_id, registration_stored_sha256)
        ).status
        is AuthorityStatus.CREATED
    )

    class DeniedAttemptAuthority:
        def get_lineage_state(self, contract_id, lineage_id):
            return base_context.authority.get_lineage_state(contract_id, lineage_id)

        def claim_attempt(self, _claim):
            return AuthorityResult(AuthorityStatus.DENIED)

    context = replace(base_context, authority=DeniedAttemptAuthority())
    published: list[object] = []
    fetches: list[object] = []
    monkeypatch.setattr(offline, "_rows", lambda _path, _built: [])
    monkeypatch.setattr(
        offline,
        "_registered_selection_sha256",
        lambda _context, _path, _selected: registration_stored_sha256,
    )
    monkeypatch.setattr(
        offline, "publish_blob", lambda *_args, **_kwargs: published.append(object())
    )
    monkeypatch.setattr(offline, "_fetch", lambda *_args, **_kwargs: fetches.append(object()))
    with (
        offline.lifecycle_context(context),
        pytest.raises(AuthorityDeniedError, match="AUTHORITY_ATTEMPT_DENIED"),
    ):
        offline.evaluate_holdout(
            root, root / "evaluation.json", opened_path, selection_path, dataset_path
        )

    assert published == []
    assert fetches == []
    assert not (root / "receipts" / "evaluation.json").exists()


def test_reproducibility_rejects_missing_and_invalid_model_identity():
    evaluation = Evaluation((1,), (1,), (0.8,), 0.5, 0.2, 0.3)

    missing = reproducibility_gate(
        evaluation, evaluation, first_model_sha256="", second_model_sha256="a" * 64
    )
    invalid = reproducibility_gate(
        evaluation, evaluation, first_model_sha256="A" * 64, second_model_sha256="a" * 64
    )

    assert missing.reason == "HOLDOUT_REPRODUCIBILITY_MODEL_IDENTITY_MISSING"
    assert invalid.reason == "HOLDOUT_REPRODUCIBILITY_MODEL_IDENTITY_INVALID"


def test_cross_root_promotion_is_rejected(tmp_path):
    context = _lifecycle_context(tmp_path)
    origin = tmp_path / "origin"
    destination = tmp_path / "destination"
    origin.mkdir()
    destination.mkdir()
    dataset_sha256 = "a" * 64
    authority_sha256 = canonical_hash(
        {"artifact_root": str(origin.resolve()), "dataset_sha256": dataset_sha256}
    )
    evaluation_path = origin / "evaluation.json"
    evaluation = _persist_receipt(
        context,
        evaluation_path,
        "EVALUATED",
        "b" * 64,
        {
            "artifact_root": str(origin.resolve()),
            "dataset_sha256": dataset_sha256,
            "authority_sha256": authority_sha256,
        },
    )
    parity_path = origin / "parity.json"
    _persist_receipt(
        context,
        parity_path,
        "PARITY_VERIFIED",
        evaluation.sha256,
        {
            "artifact_root": str(origin.resolve()),
            "dataset_sha256": dataset_sha256,
            "authority_sha256": authority_sha256,
        },
    )

    with (
        offline.lifecycle_context(context),
        pytest.raises(ArtifactError, match="different artifact root"),
    ):
        offline.promote(destination, destination / "promoted.json", parity_path, evaluation_path)


def test_evaluation_requires_aligned_cardinality_and_artifacts_require_one_final_lf(tmp_path):
    with pytest.raises(ArtifactError, match="equal length"):
        offline.evaluate((1,), (1, 0), (0.8,), 0.5)

    path = tmp_path / "artifact.json"
    path.write_bytes(canonical_json_bytes({"value": 1}))
    with pytest.raises(ArtifactError, match="one final LF"):
        read_json(path)
    path.write_bytes(canonical_json_bytes({"value": 1}) + b"\n\n")
    with pytest.raises(ArtifactError, match="one final LF"):
        read_json(path)


def test_promotion_producer_emits_runtime_loadable_exact_bundle(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    context = _lifecycle_context(tmp_path)
    model = model_document(
        feature_names=TEAM_FEATURES,
        imputation_values=(0.0,) * len(TEAM_FEATURES),
        scaler_mean=(0.0,) * len(TEAM_FEATURES),
        scaler_scale=(1.0,) * len(TEAM_FEATURES),
        coefficients=(0.0,) * len(TEAM_FEATURES),
        intercept=0.0,
        training_contract_sha256="d" * 64,
    )
    model_digests = DigestSet.for_json(model, semantic_document=model)
    registration = replace(
        _selection_registration(context),
        model_semantic_sha256=model_semantic_sha256(model),
        model_canonical_sha256=model_digests.canonical_sha256,
        model_stored_sha256=model_digests.stored_sha256,
    )
    context.authority.register_selection(registration)
    open_claim = OpenClaim(
        context.contract_id,
        context.lineage_id,
        _stored_registration_sha256(registration),
    )
    context.authority.claim_open(open_claim)
    context.authority.claim_attempt(
        AttemptClaim(
            context.contract_id,
            context.lineage_id,
            "attempt-" + ("b" * 32),
            _stored_claim_sha256(open_claim),
        )
    )
    model_path = root / "canonical-model.json"
    write_new_json(model_path, model)
    dataset_sha256 = "2" * 64
    authority_sha256 = canonical_hash(
        {"artifact_root": str(root.resolve()), "dataset_sha256": dataset_sha256}
    )
    evaluation_payload = {
        "selection_sha256": "3" * 64,
        "dataset_sha256": dataset_sha256,
        "candidate_lock_receipt_sha256": "a" * 64,
        "holdout_open_receipt_sha256": "b" * 64,
        "artifact_root": str(root.resolve()),
        "authority_sha256": authority_sha256,
        "authority_selection_registration_stored_sha256": _stored_registration_sha256(registration),
        "authority_open_claim_stored_sha256": _stored_claim_sha256(open_claim),
        "authority_attempt_claim_stored_sha256": _stored_claim_sha256(
            AttemptClaim(
                context.contract_id,
                context.lineage_id,
                "attempt-" + ("b" * 32),
                _stored_claim_sha256(open_claim),
            )
        ),
        "canonical_model_path": str(model_path),
        "model_sha256": model_semantic_sha256(model),
        "canonical_model_artifact_sha256": artifact_sha256(model_path),
        "holdout_rows_sha256": "4" * 64,
        "holdout_rows_artifact_sha256": "5" * 64,
        "holdout_rowset_sha256": "6" * 64,
        "holdout_label_sha256": "7" * 64,
        "baseline_sha256": "8" * 64,
        "sklearn_oracle_train_rowset_sha256": "9" * 64,
    }
    evaluation_path = root / "evaluation.json"
    evaluation = _persist_receipt(
        context,
        evaluation_path,
        "EVALUATED",
        "a" * 64,
        evaluation_payload,
        artifact_documents={"canonical_model": model},
    )
    parity_payload = {
        "evaluation_sha256": evaluation.sha256,
        **{
            field: evaluation_payload[field]
            for field in (
                "artifact_root",
                "authority_sha256",
                "dataset_sha256",
                "candidate_lock_receipt_sha256",
                "holdout_open_receipt_sha256",
                "model_sha256",
                "canonical_model_artifact_sha256",
                "authority_selection_registration_stored_sha256",
                "authority_open_claim_stored_sha256",
                "authority_attempt_claim_stored_sha256",
                "holdout_rows_artifact_sha256",
                "holdout_rowset_sha256",
                "holdout_label_sha256",
                "baseline_sha256",
                "sklearn_oracle_train_rowset_sha256",
            )
        },
    }
    parity_path = root / "parity.json"
    parity = _persist_receipt(
        context,
        parity_path,
        "PARITY_VERIFIED",
        evaluation.sha256,
        parity_payload,
    )

    with offline.lifecycle_context(context):
        assert offline.promote(root, root / "promoted.json", parity_path, evaluation_path) == 0

    wrapper = read_json(root / "receipts" / "promoted.json")
    blobs = wrapper["blobs"]
    assert set(blobs) == {"manifest", "model", "receipt"}
    manifest = read_json(root / blobs["manifest"]["path"])
    for key, source in (("model", model), ("manifest", manifest)):
        descriptor = blobs[key]
        raw = canonical_json_bytes(source)
        assert descriptor["canonical_sha256"] == sha256_hex(raw)
        assert descriptor["stored_sha256"] == sha256_hex(raw + b"\n")
        assert descriptor["canonical_size"] == len(raw)
        assert descriptor["stored_size"] == len(raw) + 1
    bundle = PromotedBundle.from_paths(
        root / blobs["model"]["path"],
        root / blobs["manifest"]["path"],
    )
    promoted = offline._receipt_from(root / "promoted.json", "PROMOTED")
    assert bundle.model_version == f"sha256:{model_semantic_sha256(model)}"
    assert promoted.predecessor_sha256 == parity.sha256


def test_terminal_rejects_unknown_reason_without_publication(tmp_path) -> None:
    output = tmp_path / "terminal.json"

    with pytest.raises(ArtifactError, match="reason code is not frozen"):
        offline._terminal(output, "REJECTED", "UNKNOWN_REASON")

    assert not output.exists()
    assert not (tmp_path / "receipts" / output.name).exists()


@pytest.mark.parametrize(
    "binding",
    ("missing-open", "missing-attempt", "mismatched-open", "mismatched-attempt"),
)
def test_promotion_rejects_unbound_open_or_attempt_before_promoted_publication(
    tmp_path, binding: str
) -> None:
    root = tmp_path / binding
    root.mkdir()
    context = replace(
        _lifecycle_context(tmp_path),
        run_id="00000000-0000-0000-0000-00000000000"
        + str(
            ("missing-open", "missing-attempt", "mismatched-open", "mismatched-attempt").index(
                binding
            )
            + 2
        ),
    )
    model = model_document(
        feature_names=TEAM_FEATURES,
        imputation_values=(0.0,) * len(TEAM_FEATURES),
        scaler_mean=(0.0,) * len(TEAM_FEATURES),
        scaler_scale=(1.0,) * len(TEAM_FEATURES),
        coefficients=(0.0,) * len(TEAM_FEATURES),
        intercept=0.0,
        training_contract_sha256="d" * 64,
    )
    model_path = root / "canonical-model.json"
    write_new_json(model_path, model)
    registration = replace(
        _selection_registration(context),
        model_semantic_sha256=model_semantic_sha256(model),
        model_canonical_sha256=DigestSet.for_json(model, semantic_document=model).canonical_sha256,
        model_stored_sha256=DigestSet.for_json(model, semantic_document=model).stored_sha256,
    )
    registration_digest = _stored_registration_sha256(registration)
    open_claim = OpenClaim(context.contract_id, context.lineage_id, registration_digest)
    attempt_claim = AttemptClaim(
        context.contract_id,
        context.lineage_id,
        "attempt-" + ("b" * 32),
        _stored_claim_sha256(open_claim),
    )
    assert context.authority.register_selection(registration).status.name == "CREATED"
    if binding != "missing-open":
        assert context.authority.claim_open(open_claim).status.name == "CREATED"
    if binding not in {"missing-open", "missing-attempt"}:
        assert context.authority.claim_attempt(attempt_claim).status.name == "CREATED"

    dataset_sha256 = "2" * 64
    authority_sha256 = canonical_hash(
        {"artifact_root": str(root.resolve()), "dataset_sha256": dataset_sha256}
    )
    evaluation_payload = {
        "selection_sha256": "3" * 64,
        "dataset_sha256": dataset_sha256,
        "candidate_lock_receipt_sha256": "a" * 64,
        "holdout_open_receipt_sha256": "b" * 64,
        "artifact_root": str(root.resolve()),
        "authority_sha256": authority_sha256,
        "authority_selection_registration_stored_sha256": registration_digest,
        "authority_open_claim_stored_sha256": (
            "c" * 64 if binding == "mismatched-open" else _stored_claim_sha256(open_claim)
        ),
        "authority_attempt_claim_stored_sha256": (
            "d" * 64 if binding == "mismatched-attempt" else _stored_claim_sha256(attempt_claim)
        ),
        "canonical_model_path": str(model_path),
        "model_sha256": model_semantic_sha256(model),
        "canonical_model_artifact_sha256": artifact_sha256(model_path),
        "holdout_rows_sha256": "4" * 64,
        "holdout_rows_artifact_sha256": "5" * 64,
        "holdout_rowset_sha256": "6" * 64,
        "holdout_label_sha256": "7" * 64,
        "baseline_sha256": "8" * 64,
        "sklearn_oracle_train_rowset_sha256": "9" * 64,
    }
    evaluation_path = root / "evaluation.json"
    evaluation = _persist_receipt(
        context,
        evaluation_path,
        "EVALUATED",
        "a" * 64,
        evaluation_payload,
        artifact_documents={"canonical_model": model},
    )
    parity_path = root / "parity.json"
    _persist_receipt(
        context,
        parity_path,
        "PARITY_VERIFIED",
        evaluation.sha256,
        {
            "evaluation_sha256": evaluation.sha256,
            **{
                field: evaluation_payload[field]
                for field in (
                    "artifact_root",
                    "authority_sha256",
                    "dataset_sha256",
                    "candidate_lock_receipt_sha256",
                    "holdout_open_receipt_sha256",
                    "model_sha256",
                    "canonical_model_artifact_sha256",
                    "authority_selection_registration_stored_sha256",
                    "authority_open_claim_stored_sha256",
                    "authority_attempt_claim_stored_sha256",
                    "holdout_rows_artifact_sha256",
                    "holdout_rowset_sha256",
                    "holdout_label_sha256",
                    "baseline_sha256",
                    "sklearn_oracle_train_rowset_sha256",
                )
            },
        },
    )
    blobs_before = tuple(sorted((root / "blobs" / "sha256").iterdir()))

    with (
        offline.lifecycle_context(context),
        pytest.raises(ArtifactError, match="AUTHORITY_PROMOTION_BINDING_DENIED"),
    ):
        offline.promote(root, root / "promoted.json", parity_path, evaluation_path)

    assert not (root / "promoted.json").exists()
    assert not (root / "receipts" / "promoted.json").exists()
    assert tuple(sorted((root / "blobs" / "sha256").iterdir())) == blobs_before


def test_durable_response_without_success_attempt_evidence_is_not_replayed(
    tmp_path, monkeypatch
) -> None:
    opened, capability = selected_lifecycle().open_holdout({"release": "2025"})
    attempt = opened.attempt_acquisition(capability, {"artifact_root": str(tmp_path)}).receipt
    operation_id = "restart-replay"
    response = {
        "schema": "mlb_predictor.holdout-attempt-response.v1",
        "attempt_receipt_sha256": attempt.sha256,
        "games": [],
        "games_sha256": canonical_hash([]),
    }
    published = publish_blob(tmp_path, response, operation_id=operation_id, role="content")
    expected_digests = published.digests

    def fatal_transport(*_args, **_kwargs):
        raise AssertionError("durable successful response replay must not touch transport")

    monkeypatch.setattr(offline, "_fetch", fatal_transport)
    restarted = recover_publication(tmp_path, "evaluation.json", operation_id=operation_id)
    replayed = offline._replay_holdout_response(restarted, attempt.sha256)

    assert restarted.state is PublicationState.BLOB_ONLY
    assert restarted.blob_paths == (published.path,)
    assert replayed is None
    assert DigestSet.for_json(read_json(published.path)) == expected_digests
    assert published.path.read_bytes() == canonical_json_bytes(response) + b"\n"


def test_durable_attempt_events_bind_transport_configuration_and_failed_recovery(tmp_path) -> None:
    operation_id = "provenance-failed"
    observer = offline._DurableHoldoutAttemptObserver(tmp_path, operation_id)
    started_at = datetime(2025, 4, 1, 17, tzinfo=UTC)
    observer.on_attempt_started(
        PhysicalAttemptStarted(
            endpoint="schedule",
            request_hash="a" * 64,
            logical_request_id="a" * 64,
            url_sha256="b" * 64,
            base_url_sha256="c" * 64,
            retry_policy_sha256="d" * 64,
            client_version="mlb-predictor-pr1/1",
            attempt=0,
            timeout=15.0,
            started_at=started_at,
        )
    )
    observer.on_attempt_finished(
        PhysicalAttemptFinished(
            endpoint="schedule",
            request_hash="a" * 64,
            logical_request_id="a" * 64,
            url_sha256="b" * 64,
            base_url_sha256="c" * 64,
            retry_policy_sha256="d" * 64,
            client_version="mlb-predictor-pr1/1",
            attempt=0,
            timeout=15.0,
            started_at=started_at,
            finished_at=datetime(2025, 4, 1, 17, 1, tzinfo=UTC),
            outcome="transport_error",
            status=None,
            error_type="TimeoutError",
            response_sha256=None,
            response_size=None,
            retry_delay_seconds=None,
            retry_reason=None,
        )
    )

    recovery = recover_publication(tmp_path, "evaluation.json", operation_id=operation_id)
    documents = [read_json(path) for path in recovery.blob_paths]

    assert recovery.state is PublicationState.BLOB_ONLY
    assert offline._holdout_recovery_status(recovery) == "failed"
    assert {document["event"] for document in documents} == {"started", "finished"}
    finished, started = sorted(documents, key=lambda document: str(document["event"]))
    assert set(finished) == {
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
        "finished_at",
        "outcome",
        "status",
        "error_type",
        "response_sha256",
        "response_size",
        "retry_delay_seconds",
        "retry_reason",
    }
    assert set(started) == {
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
    assert finished["schema"] == started["schema"] == "mlb_predictor.holdout-attempt-event.v2"
    assert finished["url_sha256"] == started["url_sha256"] == "b" * 64
    assert finished["base_url_sha256"] == started["base_url_sha256"] == "c" * 64
    assert finished["retry_policy_sha256"] == started["retry_policy_sha256"] == "d" * 64
    assert finished["finished_at"] == "2025-04-01T17:01:00+00:00"
    paths_by_event = {read_json(path)["event"]: path for path in recovery.blob_paths}
    tampered_finished = {**finished, "unexpected": True}
    tampered_path = tmp_path / "tampered-finished.json"
    write_new_json(tampered_path, tampered_finished)
    tampered_recovery = type(
        "Recovery",
        (),
        {
            "state": PublicationState.BLOB_ONLY,
            "blob_paths": (paths_by_event["started"], tampered_path),
        },
    )()
    assert offline._holdout_recovery_status(tampered_recovery) == "unknown"


@pytest.mark.parametrize("staged_name", ("foreign", "receipt-output.json"))
def test_lifecycle_publication_rejects_foreign_or_malformed_temp_only_staging(
    tmp_path, staged_name: str
) -> None:
    context = _lifecycle_context(tmp_path)
    output = tmp_path / "output.json"
    operation_id = f"{context.run_id}-REJECTED"
    staging = tmp_path / ".staging" / operation_id
    staging.mkdir(parents=True)
    (staging / staged_name).write_bytes(b"malformed staging bytes\n")

    with offline.lifecycle_context(context), pytest.raises(ArtifactError):
        offline._receipt(output, "REJECTED", "a" * 64, {"decision": "REJECTED"})

    assert recover_publication(tmp_path, output.name, operation_id=operation_id).state is (
        PublicationState.TEMP_ONLY
    )
    assert not (tmp_path / "receipts" / output.name).exists()
