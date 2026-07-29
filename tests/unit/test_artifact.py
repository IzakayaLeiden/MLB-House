import math
import os
from dataclasses import replace

import pytest

from mlb_predictor.modeling import artifact
from mlb_predictor.modeling.artifact import (
    ArtifactError,
    DigestSet,
    PublicationState,
    PublishedBlob,
    Receipt,
    canonical_hash,
    canonical_json_bytes,
    publish_blob,
    publish_receipt,
    read_json,
    recover_publication,
    sha256_hex,
    write_new_json,
)
from mlb_predictor.modeling.runtime import RuntimeModel, model_document

_HASH = "a" * 64


def _model_document() -> dict[str, object]:
    return model_document(
        feature_names=("rating",),
        imputation_values=(0.0,),
        scaler_mean=(0.0,),
        scaler_scale=(1.0,),
        coefficients=(1.0,),
        intercept=0.0,
        training_contract_sha256=_HASH,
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


def test_runtime_model_fails_closed_on_schema_and_unknown_key_corruption() -> None:
    document = _model_document()
    unknown_key_corrupt = dict(document, unexpected_key="0" * 64)

    with pytest.raises(ArtifactError, match="schema keys mismatch"):
        RuntimeModel.from_document(unknown_key_corrupt)

    schema_corrupt = dict(document, schema_version="mlb_predictor.logistic.v0")
    with pytest.raises(ArtifactError, match="schema keys mismatch"):
        RuntimeModel.from_document(schema_corrupt)


def test_digest_domains_distinguish_canonical_and_final_lf() -> None:
    document = {"a": 1}
    canonical = canonical_json_bytes(document)
    digests = DigestSet.for_json(document, semantic_document={"meaning": "one"})

    assert digests.canonical_sha256 == sha256_hex(canonical)
    assert digests.stored_sha256 == sha256_hex(canonical + b"\n")
    assert digests.canonical_sha256 != digests.stored_sha256
    assert digests.canonical_size + 1 == digests.stored_size
    assert digests.semantic_sha256 == canonical_hash({"meaning": "one"})


def test_publish_blob_adopts_exact_bytes_and_rejects_content_address_collision(tmp_path) -> None:
    root = tmp_path / "artifacts"
    blob = publish_blob(root, {"a": 1}, operation_id="op-1", role="content")
    adopted = publish_blob(root, {"a": 1}, operation_id="op-2", role="content")

    assert adopted.path == blob.path
    blob.path.write_bytes(b'{"a":2}\n')
    with pytest.raises(ArtifactError, match="collision"):
        publish_blob(root, {"a": 1}, operation_id="op-3", role="content")


def test_receipt_is_commit_point_and_recovery_reopens_every_descriptor(tmp_path) -> None:
    root = tmp_path / "artifacts"
    blob = publish_blob(root, {"a": 1}, operation_id="op-1", role="content")

    assert (
        recover_publication(root, "receipt.json", operation_id="op-1").state
        is PublicationState.BLOB_ONLY
    )
    receipt = publish_receipt(
        root,
        "receipt.json",
        {"kind": "test"},
        operation_id="op-1",
        blobs={"input": blob},
    )
    recovered = recover_publication(root, "receipt.json", operation_id="op-1")
    assert recovered.state is PublicationState.COMMITTED
    assert recovered.receipt_path == receipt
    assert recovered.blob_paths == (blob.path,)

    blob.path.write_bytes(b'{"a":2}\n')
    assert (
        recover_publication(root, "receipt.json", operation_id="op-1").state
        is PublicationState.CORRUPT
    )


def test_recovery_distinguishes_abandoned_staging_from_absence(tmp_path) -> None:
    root = tmp_path / "artifacts"
    assert (
        recover_publication(root, "receipt.json", operation_id="op-1").state
        is PublicationState.ABSENT
    )

    staging = root / ".staging" / "op-1"
    staging.mkdir(parents=True)
    (staging / "receipt-receipt.json").write_bytes(b"partial")
    assert (
        recover_publication(root, "receipt.json", operation_id="op-1").state
        is PublicationState.TEMP_ONLY
    )


@pytest.mark.parametrize(
    ("component", "publishes_receipt"),
    [
        ("blobs", False),
        ("blobs/sha256", False),
        (".staging", False),
        (".staging/op-1", False),
        (".publications", False),
        (".publications/op-1", False),
        (".publications/op-1/blobs", False),
        ("receipts", True),
    ],
)
def test_publication_rejects_symlinked_intermediate_components(
    tmp_path, component: str, publishes_receipt: bool
) -> None:
    root = tmp_path / "artifacts"
    outside = tmp_path / "outside"
    outside.mkdir()
    path = root / component
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside, target_is_directory=True)

    if publishes_receipt:
        path.unlink()
        blob = publish_blob(root, {"a": 1}, operation_id="op-1", role="content")
        path.symlink_to(outside, target_is_directory=True)
        with pytest.raises(ArtifactError, match="unsafe publication"):
            publish_receipt(
                root,
                "receipt.json",
                {"kind": "test"},
                operation_id="op-1",
                blobs={"input": blob},
            )
    else:
        with pytest.raises(ArtifactError, match="unsafe publication"):
            publish_blob(root, {"a": 1}, operation_id="op-1", role="content")
    assert not any(outside.iterdir())


@pytest.mark.parametrize(
    "component",
    ("receipts", ".staging", ".publications", ".publications/op-1"),
)
def test_recovery_classifies_symlinked_optional_components_as_corrupt(
    tmp_path, component: str
) -> None:
    root = tmp_path / "artifacts"
    outside = tmp_path / "outside"
    outside.mkdir()
    path = root / component
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside, target_is_directory=True)

    recovery = recover_publication(root, "receipt.json", operation_id="op-1")

    assert recovery.state is PublicationState.CORRUPT
    assert "unsafe publication directory" in recovery.detail


def test_publication_rejects_symlinked_root_ancestor_without_writing_outside(tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ArtifactError, match="root ancestor"):
        publish_blob(link / "artifacts", {"a": 1}, operation_id="op-root", role="content")

    assert not (outside / "artifacts").exists()


def test_recovery_accepts_exact_committed_receipt_staging_duplicate(tmp_path) -> None:
    root = tmp_path / "artifacts"
    blob = publish_blob(root, {"a": 1}, operation_id="op-recover", role="content")
    receipt = publish_receipt(
        root,
        "receipt.json",
        {"kind": "test"},
        operation_id="op-recover",
        blobs={"input": blob},
    )
    staging = root / ".staging" / "op-recover"
    staging.mkdir(parents=True)
    (staging / "receipt-receipt.json").write_bytes(receipt.read_bytes())

    recovered = recover_publication(root, "receipt.json", operation_id="op-recover")

    assert recovered.state is PublicationState.COMMITTED


def test_recovery_rejects_wrong_staging_name_with_committed_bytes(tmp_path) -> None:
    root = tmp_path / "artifacts"
    blob = publish_blob(root, {"a": 1}, operation_id="op-wrong-name", role="content")
    receipt = publish_receipt(
        root,
        "receipt.json",
        {"kind": "test"},
        operation_id="op-wrong-name",
        blobs={"input": blob},
    )
    staging = root / ".staging" / "op-wrong-name"
    staging.mkdir(parents=True)
    (staging / "blob-lookalike").write_bytes(receipt.read_bytes())

    recovered = recover_publication(root, "receipt.json", operation_id="op-wrong-name")

    assert recovered.state is PublicationState.CORRUPT


def test_publish_receipt_rejects_forged_semantic_digest(tmp_path) -> None:
    root = tmp_path / "artifacts"
    blob = publish_blob(root, {"a": 1}, operation_id="op-semantic", role="content")
    forged = PublishedBlob(
        blob.path,
        replace(blob.digests, semantic_sha256="b" * 64),
        blob.role,
    )

    with pytest.raises(ArtifactError, match="semantic binding"):
        publish_receipt(
            root,
            "receipt.json",
            {"kind": "test"},
            operation_id="op-semantic",
            blobs={"input": forged},
        )


@pytest.mark.parametrize("state", ("", True, 1))
def test_receipt_state_requires_a_nonempty_string(state: object) -> None:
    with pytest.raises(ArtifactError, match="state"):
        Receipt.create(state=state, predecessor_sha256=None, payload={})  # type: ignore[arg-type]

    document = {
        "payload": {},
        "predecessor_sha256": None,
        "sha256": "0" * 64,
        "state": state,
    }
    with pytest.raises(ArtifactError, match="schema"):
        Receipt.parse(document)


def test_semantic_roles_require_a_semantic_identity_document(tmp_path) -> None:
    with pytest.raises(ArtifactError, match="semantic blob roles"):
        publish_blob(
            tmp_path / "artifacts",
            {"model": 1},
            operation_id="semantic-role",
            role="model",
        )

    blob = publish_blob(
        tmp_path / "artifacts",
        {"model": 1},
        operation_id="semantic-role",
        role="model",
        semantic_document={"predictive": 1},
    )
    assert blob.digests.semantic_sha256 == canonical_hash({"predictive": 1})


def test_non_posix_storage_fails_before_any_publication_mutation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(os, "name", "nt")
    root = tmp_path / "artifacts"

    from mlb_predictor.errors import StorageCapabilityError

    with pytest.raises(StorageCapabilityError, match="STORAGE_CAPABILITY_UNAVAILABLE"):
        publish_blob(root, {"a": 1}, operation_id="unsupported", role="content")
    assert not root.exists()


def test_selected_filesystem_preflight_fails_before_product_mutation(tmp_path, monkeypatch) -> None:
    from mlb_predictor.errors import StorageCapabilityError

    root = tmp_path / "artifacts"

    def unsupported_link(*args, **kwargs):
        raise OSError("unsupported")

    monkeypatch.setattr(os, "link", unsupported_link)
    with pytest.raises(StorageCapabilityError, match="selected filesystem"):
        publish_blob(root, {"a": 1}, operation_id="unsupported-fs", role="content")

    assert not (root / "blobs").exists()
    assert not (root / ".publication-probe").exists()


def test_publication_rejects_root_swap_after_preflight(tmp_path, monkeypatch) -> None:
    root = tmp_path / "artifacts"
    original_link = os.link
    moved = tmp_path / "moved"
    swapped = False

    def swap_root(*args, **kwargs):
        nonlocal swapped
        if not swapped:
            swapped = True
            root.rename(moved)
            root.mkdir()
        return original_link(*args, **kwargs)

    monkeypatch.setattr(os, "link", swap_root)
    with pytest.raises(ArtifactError, match="publication root changed"):
        publish_blob(root, {"a": 1}, operation_id="root-swap", role="content")

    assert not (root / "blobs").exists()
    assert not (moved / "blobs").exists()


def test_recovery_fails_closed_when_root_swaps_after_receipt_validation(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "artifacts"
    blob = publish_blob(root, {"a": 1}, operation_id="late-swap", role="content")
    publish_receipt(
        root,
        "receipt.json",
        {"kind": "test"},
        operation_id="late-swap",
        blobs={"input": blob},
    )
    original_validate = artifact._validate_receipt
    moved = tmp_path / "moved"
    swapped = False

    def validate_then_swap(*args, **kwargs):
        nonlocal swapped
        result = original_validate(*args, **kwargs)
        if not swapped:
            swapped = True
            root.rename(moved)
            root.mkdir()
        return result

    monkeypatch.setattr(artifact, "_validate_receipt", validate_then_swap)
    recovery = recover_publication(root, "receipt.json", operation_id="late-swap")

    assert swapped
    assert recovery.state is PublicationState.CORRUPT
    assert "publication root identity changed" in recovery.detail
    assert (moved / "receipts" / "receipt.json").exists()
    assert not (root / "receipts" / "receipt.json").exists()
