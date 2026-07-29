from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from mlb_predictor.modeling.artifact import canonical_json_bytes, sha256_hex
from mlb_predictor.modeling.authority import (
    AttemptClaim,
    AuthorityStatus,
    LocalMhalFake,
    OpenClaim,
    RejectionTombstone,
    SelectionRegistration,
)

DIGEST = "a" * 64
OTHER = "b" * 64
COMMIT = "c" * 40
SEALED = "2024-12-31T23:59:59Z"
KNOWN = "2025-01-01T00:00:00Z"
REGISTERED = "2025-01-02T00:00:00Z"


def selection(lineage_id: str = "lineage-001") -> SelectionRegistration:
    return SelectionRegistration(
        contract_id="synthetic-contract-v1",
        lineage_id=lineage_id,
        source_commit=COMMIT,
        config_semantic_sha256=DIGEST,
        config_canonical_sha256=DIGEST,
        config_stored_sha256=DIGEST,
        dataset_semantic_sha256=DIGEST,
        dataset_canonical_sha256=DIGEST,
        dataset_stored_sha256=DIGEST,
        candidate_policy_semantic_sha256=DIGEST,
        candidate_policy_canonical_sha256=DIGEST,
        candidate_policy_stored_sha256=DIGEST,
        selection_semantic_sha256=DIGEST,
        selection_canonical_sha256=DIGEST,
        selection_stored_sha256=DIGEST,
        model_semantic_sha256=DIGEST,
        model_canonical_sha256=DIGEST,
        model_stored_sha256=DIGEST,
        sealed_at=SEALED,
        first_knowledge_at=KNOWN,
        policy_version="policy-v1",
        approver_signatures=("signature",),
    )


def tombstone(lineage_id: str = "lineage-001") -> RejectionTombstone:
    return RejectionTombstone(
        contract_id="synthetic-contract-v1",
        lineage_id=lineage_id,
        terminal_reason="HOLDOUT_PERFORMANCE_FAILED",
        first_knowledge_at=KNOWN,
        registered_at=REGISTERED,
        source_commit=COMMIT,
        selection_receipt_internal_sha256=DIGEST,
        selection_receipt_canonical_sha256=DIGEST,
        selection_receipt_stored_sha256=DIGEST,
        holdout_open_receipt_internal_sha256=DIGEST,
        holdout_open_receipt_canonical_sha256=DIGEST,
        holdout_open_receipt_stored_sha256=DIGEST,
        holdout_acquired_receipt_internal_sha256=DIGEST,
        holdout_acquired_receipt_canonical_sha256=DIGEST,
        holdout_acquired_receipt_stored_sha256=DIGEST,
        evaluation_receipt_internal_sha256=DIGEST,
        evaluation_receipt_canonical_sha256=DIGEST,
        evaluation_receipt_stored_sha256=DIGEST,
        selected_model_semantic_sha256=DIGEST,
        selected_model_canonical_sha256=DIGEST,
        selected_model_stored_sha256=DIGEST,
        evidence_vault_uri="worm://evidence",
        evidence_inventory_sha256=DIGEST,
        import_attestation_sha256=DIGEST,
        approver_ids=("approver-001",),
    )


def stored(request: object) -> str:
    return sha256_hex(canonical_json_bytes(request.__dict__) + b"\n")


def test_exact_versioned_documents_and_claim_bindings_are_atomic(tmp_path: Path) -> None:
    authority = LocalMhalFake(tmp_path / "authority.json")
    registered = selection()
    assert authority.register_selection(registered).status is AuthorityStatus.CREATED
    assert authority.register_selection(registered).status is AuthorityStatus.EXISTS_SAME
    assert (
        authority.register_selection(replace(registered, policy_version="policy-v2")).status
        is AuthorityStatus.DENIED
    )
    assert (
        authority.claim_open(
            OpenClaim(registered.contract_id, registered.lineage_id, "f" * 64)
        ).status
        is AuthorityStatus.DENIED
    )

    opened = OpenClaim(registered.contract_id, registered.lineage_id, stored(registered))
    assert authority.claim_open(opened).status is AuthorityStatus.CREATED
    assert authority.claim_open(opened).status is AuthorityStatus.EXISTS_SAME
    assert (
        authority.claim_attempt(
            AttemptClaim(registered.contract_id, registered.lineage_id, "attempt-bad", "f" * 64)
        ).status
        is AuthorityStatus.DENIED
    )
    attempted = AttemptClaim(
        registered.contract_id, registered.lineage_id, "attempt-001", stored(opened)
    )
    assert authority.claim_attempt(attempted).status is AuthorityStatus.CREATED
    assert authority.claim_attempt(attempted).status is AuthorityStatus.EXISTS_SAME
    restarted = LocalMhalFake(tmp_path / "authority.json")
    state = restarted.get_lineage_state(registered.contract_id, registered.lineage_id)
    assert state.status is AuthorityStatus.EXISTS_SAME
    assert state.lineage_state is not None
    assert state.lineage_state.selection == registered
    assert state.lineage_state.open_claim == opened
    assert state.lineage_state.attempt_claim == attempted


def test_tombstone_denies_existing_and_fresh_lineages_in_contract(tmp_path: Path) -> None:
    authority = LocalMhalFake(tmp_path / "authority.json")
    assert authority.register_rejection_tombstone(tombstone()).status is AuthorityStatus.CREATED
    assert authority.register_rejection_tombstone(tombstone()).status is AuthorityStatus.EXISTS_SAME
    assert authority.register_selection(selection()).status is AuthorityStatus.DENIED
    assert authority.register_selection(selection("lineage-002")).status is AuthorityStatus.DENIED


def test_malformed_or_unavailable_fake_never_authorizes(tmp_path: Path) -> None:
    path = tmp_path / "authority.json"
    assert (
        LocalMhalFake(path, available=False).register_selection(selection()).status
        is AuthorityStatus.UNAVAILABLE
    )
    path.write_bytes(canonical_json_bytes({"lineages": {"bad": {}}}) + b"\n")
    assert (
        LocalMhalFake(path).get_lineage_state("synthetic-contract-v1", "lineage-001").status
        is AuthorityStatus.UNAVAILABLE
    )


def test_restart_recovers_only_valid_fsynced_temp_and_refuses_official_contract(
    tmp_path: Path,
) -> None:
    path = tmp_path / "authority.json"
    authority = LocalMhalFake(path)
    assert authority.register_selection(selection()).status is AuthorityStatus.CREATED
    path.replace(path.with_name(path.name + ".tmp"))
    assert (
        authority.get_lineage_state("synthetic-contract-v1", "lineage-001").status
        is AuthorityStatus.EXISTS_SAME
    )
    assert (
        LocalMhalFake(tmp_path / "other.json")
        .register_selection(replace(selection(), contract_id="mlb-stats-2025-v1"))
        .status
        is AuthorityStatus.DENIED
    )


def test_post_knowledge_registration_is_denied_without_state_mutation(tmp_path: Path) -> None:
    authority = LocalMhalFake(tmp_path / "authority.json")
    assert (
        authority.register_selection(
            replace(selection(), sealed_at=KNOWN, first_knowledge_at=SEALED)
        ).status
        is AuthorityStatus.DENIED
    )
    assert not (tmp_path / "authority.json").exists()


def test_fresh_fake_recovers_valid_owned_temp_and_rejects_invalid_temp_with_official_precedence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "authority.json"
    original = LocalMhalFake(path)
    registered = selection()
    assert original.register_selection(registered).status is AuthorityStatus.CREATED
    path.replace(path.with_name(path.name + ".tmp"))

    recovered = LocalMhalFake(path)
    state = recovered.get_lineage_state(registered.contract_id, registered.lineage_id)
    assert state.status is AuthorityStatus.EXISTS_SAME
    assert state.lineage_state is not None
    assert state.lineage_state.selection == registered
    assert path.exists()
    assert not path.with_name(path.name + ".tmp").exists()

    invalid = tmp_path / "invalid-authority.json"
    invalid.with_name(invalid.name + ".tmp").write_bytes(b"not a canonical authority state\n")
    rejected = LocalMhalFake(invalid)
    assert (
        rejected.get_lineage_state(registered.contract_id, registered.lineage_id).status
        is AuthorityStatus.UNAVAILABLE
    )
    assert not invalid.exists()
    assert invalid.with_name(invalid.name + ".tmp").exists()
    assert (
        rejected.register_selection(replace(registered, contract_id="mlb-stats-2025-v1")).status
        is AuthorityStatus.DENIED
    )
