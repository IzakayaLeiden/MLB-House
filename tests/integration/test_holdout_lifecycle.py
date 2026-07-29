from datetime import UTC, datetime

import pytest

from mlb_predictor.data.version import canonical_json, sha256_hex
from mlb_predictor.mlb.client import FetchResult
from mlb_predictor.modeling import offline
from mlb_predictor.modeling.artifact import (
    ArtifactError,
    Receipt,
    canonical_hash,
    canonical_json_bytes,
    read_json,
    write_new_json,
)
from mlb_predictor.modeling.evaluate import Evaluation, parity_gate, reproducibility_gate
from mlb_predictor.modeling.holdout import HoldoutCapability, Lifecycle, LifecycleState


def test_phase0_duplicate_conflict_is_terminal_and_creates_no_downstream_artifacts(
    tmp_path, monkeypatch
):
    output = tmp_path / "availability.json"
    fetches: list[tuple[str, dict[str, str]]] = []

    class DuplicateScheduleClient:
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

    def traced_fetch(seasons, root):
        try:
            return real_fetch(seasons, root)
        except ValueError as error:
            fetch_errors.append(str(error))
            raise

    monkeypatch.setattr(offline, "MlbStatsClient", DuplicateScheduleClient)
    monkeypatch.setattr(offline, "_validate_games", unexpected_validation)
    monkeypatch.setattr(offline, "_fetch", traced_fetch)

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
    assert receipt.payload == {
        "decision": "NO_GO",
        "reason": "HISTORICAL_DUPLICATE_CONFLICT",
    }
    assert {path.name for path in tmp_path.iterdir()} == {"availability.json", "evidence"}
    assert all(
        not artifact.exists()
        for name, artifact in offline.paths(tmp_path).items()
        if name != "availability.json"
    )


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
    with pytest.raises(ArtifactError, match="expected EVALUATED receipt"):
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
    origin = tmp_path / "origin"
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    selection = Receipt.create(
        state="SELECTED",
        predecessor_sha256="a" * 64,
        payload={"artifact_root": str(origin.resolve())},
    )
    selection_path = relocated / "selection.json"
    write_new_json(selection_path, selection.document())

    with pytest.raises(ArtifactError, match="different artifact root"):
        offline.open_holdout(relocated / "holdout-open.json", selection_path)


def test_failed_acquisition_cannot_retry_with_an_alternate_output_before_fetch(
    tmp_path, monkeypatch
):
    root = tmp_path / "root"
    root.mkdir()
    dataset = Receipt.create(state="DATASET_BUILT", predecessor_sha256=None, payload={})
    selection_payload = {
        "artifact_root": str(root.resolve()),
        "dataset_sha256": dataset.sha256,
        "authority_sha256": canonical_hash(
            {"artifact_root": str(root.resolve()), "dataset_sha256": dataset.sha256}
        ),
        "model_sha256": "a" * 64,
        "model_artifact_sha256": "b" * 64,
    }
    selection = Receipt.create(
        state="SELECTED", predecessor_sha256=dataset.sha256, payload=selection_payload
    )
    opened = Receipt.create(state="HOLDOUT_OPENED", predecessor_sha256=selection.sha256, payload={})
    dataset_path = root / "dataset.json"
    selection_path = root / "selection.json"
    opened_path = root / "holdout-open.json"
    write_new_json(dataset_path, dataset.document())
    write_new_json(selection_path, selection.document())
    write_new_json(opened_path, opened.document())

    def failed_fetch(*_args, **_kwargs):
        raise offline.MlbClientError("unavailable")

    monkeypatch.setattr(offline, "_rows", lambda _built: [])
    monkeypatch.setattr(offline, "_fetch", failed_fetch)
    assert (
        offline.evaluate_holdout(
            root, root / "first.json", opened_path, selection_path, dataset_path
        )
        == 1
    )

    fetches = 0

    def counted_fetch(*_args, **_kwargs):
        nonlocal fetches
        fetches += 1
        raise AssertionError("must not fetch after an acquisition attempt")

    monkeypatch.setattr(offline, "_fetch", counted_fetch)
    with pytest.raises(ArtifactError, match="immutable artifact already exists"):
        offline.evaluate_holdout(
            root, root / "alternate.json", opened_path, selection_path, dataset_path
        )
    assert fetches == 0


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
    origin = tmp_path / "origin"
    destination = tmp_path / "destination"
    origin.mkdir()
    destination.mkdir()
    dataset_sha256 = "a" * 64
    authority_sha256 = canonical_hash(
        {"artifact_root": str(origin.resolve()), "dataset_sha256": dataset_sha256}
    )
    evaluation = Receipt.create(
        state="EVALUATED",
        predecessor_sha256="b" * 64,
        payload={
            "artifact_root": str(origin.resolve()),
            "dataset_sha256": dataset_sha256,
            "authority_sha256": authority_sha256,
        },
    )
    parity = Receipt.create(
        state="PARITY_VERIFIED",
        predecessor_sha256=evaluation.sha256,
        payload={
            "artifact_root": str(origin.resolve()),
            "dataset_sha256": dataset_sha256,
            "authority_sha256": authority_sha256,
        },
    )
    evaluation_path = origin / "evaluation.json"
    parity_path = origin / "parity.json"
    write_new_json(evaluation_path, evaluation.document())
    write_new_json(parity_path, parity.document())

    with pytest.raises(ArtifactError, match="different artifact root"):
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
