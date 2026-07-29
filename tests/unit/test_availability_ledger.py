import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import mlb_predictor.data.availability as availability_module
from mlb_predictor.data.availability import (
    AvailabilityEvidence,
    AvailabilityLedger,
    AvailabilityStatus,
)
from mlb_predictor.data.version import canonical_json, sha256_hex
from mlb_predictor.errors import (
    LedgerRecoveryError,
    StorageCapabilityError,
    StorageContainmentError,
)

CUTOFF = datetime(2025, 1, 1, tzinfo=UTC)


def evidence(
    *,
    season: int = 2014,
    completeness: float | None = 0.995,
    status: AvailabilityStatus = AvailabilityStatus.ACCEPTED,
    source_available_at: datetime | None = None,
    evidence_uri: str = "observations/evidence.json",
) -> AvailabilityEvidence:
    return AvailabilityEvidence(
        endpoint="schedule",
        params=(("season", str(season)),),
        request_id=f"request-{season}-{completeness}-{status}",
        observation_id=f"observation-{season}-{completeness}-{status}",
        fetched_at=CUTOFF + timedelta(days=1),
        source_available_at=source_available_at or CUTOFF - timedelta(seconds=1),
        cutoff_utc=CUTOFF,
        evidence_uri=evidence_uri,
        evidence_hash="a" * 64,
        evidence_type="schedule",
        seasons=(season,),
        expected=100,
        observed=100,
        completeness=completeness,
        sampling=("all",),
        counterexamples=(),
        status=status,
        reason="" if status is AvailabilityStatus.PENDING else "adjudicated",
        adjudicator="test",
        adjudicator_version="1",
        adjudicated_at=CUTOFF + timedelta(days=1),
    )


@pytest.mark.parametrize("season", [2014, 2024])
def test_ledger_accepts_boundary_season_evidence_and_threshold(tmp_path, season):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    record = evidence(season=season, completeness=0.995)

    evidence_id = ledger.append(record)
    result = ledger.gate(required_types=("schedule",))

    assert ledger.records() == (record,)
    assert result.passed is True
    assert result.status is AvailabilityStatus.ACCEPTED
    assert result.evidence_ids == (evidence_id,)


@pytest.mark.parametrize("season", [2013, 2025])
def test_ledger_rejects_seasons_outside_2014_through_2024(season):
    with pytest.raises(ValueError, match="2014 through 2024"):
        evidence(season=season)


def test_accepted_evidence_rejects_post_hoc_source_availability_equality():
    with pytest.raises(ValueError, match="strict prior source availability"):
        evidence(source_available_at=CUTOFF)


def test_gate_fails_closed_below_completeness_threshold(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence(completeness=0.994))

    result = ledger.gate(required_types=("schedule",))

    assert result.passed is False
    assert result.status is AvailabilityStatus.REJECTED
    assert result.reason == "availability completeness below threshold"


def test_gate_fails_closed_for_missing_pending_or_rejected_evidence(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")

    missing = ledger.gate(required_types=("schedule",))
    assert missing.passed is False
    assert missing.status is AvailabilityStatus.UNRESOLVED

    ledger.append(evidence(status=AvailabilityStatus.PENDING))
    pending = ledger.gate(required_types=("schedule",))
    assert pending.passed is False
    assert pending.status is AvailabilityStatus.UNRESOLVED

    rejected_ledger = AvailabilityLedger(tmp_path / "rejected.jsonl")
    rejected_ledger.append(evidence(status=AvailabilityStatus.REJECTED))
    rejected = rejected_ledger.gate(required_types=("schedule",))
    assert rejected.passed is False
    assert rejected.status is AvailabilityStatus.REJECTED


def test_gate_requires_each_evidence_type_for_each_requested_season_and_detects_tampering(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence(season=2014))

    result = ledger.gate(
        required_types=("schedule", "linescore"),
        required_seasons=(2014, 2015),
    )
    assert result.passed is False
    assert result.status is AvailabilityStatus.UNRESOLVED

    path = tmp_path / "availability.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"observed":100', b'"observed":99'))
    with pytest.raises(LedgerRecoveryError, match="LEDGER_HISTORY_TAMPERED"):
        ledger.records()


def test_evidence_rejects_naive_or_missing_availability_timestamps():
    with pytest.raises(ValueError, match="timezone-aware"):
        evidence(source_available_at=datetime(2024, 12, 31, tzinfo=UTC).replace(tzinfo=None))


@pytest.mark.parametrize(
    "uri",
    (
        "/evidence.json",
        r"C:\evidence.json",
        r"\\server\share\evidence.json",
        "https://host/evidence.json",
    ),
)
def test_evidence_rejects_absolute_or_platform_qualified_uris(uri):
    with pytest.raises(ValueError, match="contained evidence URI"):
        evidence(evidence_uri=uri)


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_completeness_and_gate_thresholds_reject_non_finite_values(tmp_path, value):
    with pytest.raises(ValueError, match="finite"):
        evidence(completeness=value)

    with pytest.raises(ValueError, match="finite"):
        AvailabilityLedger(tmp_path / "availability.jsonl").gate(
            required_types=("schedule",), minimum_completeness=value
        )


def test_ledger_chain_head_detects_deletion_reordering_and_recomputed_replacement(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    for season in (2014, 2015, 2016):
        ledger.append(evidence(season=season))
    path = tmp_path / "availability.jsonl"
    original = path.read_bytes()

    lines = original.splitlines()
    path.write_bytes(b"\n".join(lines[:-1]) + b"\n")
    with pytest.raises(LedgerRecoveryError, match="LEDGER_HISTORY_TAMPERED"):
        ledger.records()

    path.write_bytes(b"\n".join(reversed(lines)) + b"\n")
    with pytest.raises(LedgerRecoveryError, match="LEDGER_HISTORY_TAMPERED"):
        ledger.records()

    rows = [json.loads(line) for line in lines]
    rows[0]["evidence"]["observed"] = 99
    previous_hash = None
    for sequence, row in enumerate(rows, start=1):
        row["evidence_id"] = sha256_hex(row["evidence"])
        row["previous_hash"] = previous_hash
        row["sequence"] = sequence
        row.pop("row_hash")
        row["row_hash"] = sha256_hex(row)
        previous_hash = row["row_hash"]
    path.write_bytes(b"\n".join(json.dumps(row, sort_keys=True).encode() for row in rows) + b"\n")
    with pytest.raises(LedgerRecoveryError, match="LEDGER_HISTORY_TAMPERED"):
        ledger.records()


def test_concurrent_appends_preserve_every_record_and_integrity_head(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    with ThreadPoolExecutor(max_workers=4) as executor:
        evidence_ids = tuple(
            executor.map(lambda season: ledger.append(evidence(season=season)), range(2014, 2025))
        )

    reloaded = AvailabilityLedger(tmp_path / "availability.jsonl")
    assert {record.evidence_id for record in reloaded.records()} == set(evidence_ids)
    assert (tmp_path / "availability.jsonl.head").is_file()


def test_intent_schema_is_lossless_strict_and_basename_derived(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "custom.jsonl")
    record = evidence()
    row = {
        "evidence_id": record.evidence_id,
        "evidence": __import__("dataclasses").asdict(record),
        "previous_hash": None,
        "sequence": 1,
    }
    row["row_hash"] = sha256_hex(row)
    line = canonical_json(row) + b"\n"
    intent = {
        "evidence_id": record.evidence_id,
        "line_b64": __import__("base64").b64encode(line).decode("ascii"),
        "line_length": len(line),
        "line_sha256": sha256_hex(line),
        "pre_count": 0,
        "pre_head_hash": None,
        "pre_size": 0,
        "previous_hash": None,
        "row_hash": row["row_hash"],
        "sequence": 1,
        "version": 1,
    }
    raw = canonical_json(intent) + b"\n"

    assert ledger._names == {
        "ledger": "custom.jsonl",
        "head": "custom.jsonl.head",
        "lock": "custom.jsonl.lock",
        "txn": "custom.jsonl.txn",
        "txn_tmp": ".custom.jsonl.txn.tmp",
        "head_tmp": ".custom.jsonl.head.tmp",
    }
    assert ledger._parse_intent(raw) == intent
    with pytest.raises(LedgerRecoveryError, match="LEDGER_INTENT_INVALID"):
        ledger._parse_intent(raw.replace(b'"version":1', b'"version":true'))


@pytest.mark.parametrize(
    ("interrupt_at", "expected_count"),
    (
        ("after_intent_full_write", 1),
        ("after_intent_replace", 1),
        ("after_ledger_full_write", 2),
        ("after_head_replace", 2),
        ("before_intent_unlink", 2),
    ),
)
def test_restart_classifier_table(tmp_path, interrupt_at, expected_count):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence())
    original_hook = ledger._hook

    def interrupt(name):
        original_hook(name)
        if name == interrupt_at:
            raise RuntimeError("simulated durability interruption")

    ledger._hook = interrupt
    with pytest.raises(RuntimeError, match="simulated durability interruption"):
        ledger.append(evidence(season=2015))

    restarted = AvailabilityLedger(tmp_path / "availability.jsonl")
    assert len(restarted.records()) == expected_count
    assert not (tmp_path / ".availability.jsonl.txn.tmp").exists()
    assert not (tmp_path / ".availability.jsonl.head.tmp").exists()


@pytest.mark.parametrize(
    ("interrupt_at", "expected_count"),
    (
        ("after_intent_replace", 1),
        ("after_ledger_full_write", 2),
        ("after_head_replace", 2),
    ),
)
def test_recovery_crash_state_table(tmp_path, interrupt_at, expected_count):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence())
    original_hook = ledger._hook

    def interrupt(name):
        original_hook(name)
        if name == interrupt_at:
            raise RuntimeError("simulated crash boundary")

    ledger._hook = interrupt
    with pytest.raises(RuntimeError, match="simulated crash boundary"):
        ledger.append(evidence(season=2015))

    restarted = AvailabilityLedger(tmp_path / "availability.jsonl")
    assert len(restarted.records()) == expected_count
    restarted.append(evidence(season=2016))
    assert len(restarted.records()) == expected_count + 1


def test_recovery_hook_state_map_is_total_and_syscall_ordered(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    seen = []
    ledger._hook = seen.append
    ledger.append(evidence())

    assert seen == [
        "before_parent_pin",
        "after_parent_pin",
        "before_lock_open",
        "after_lock_absent_snapshot",
        "after_lock_open",
        "before_flock",
        "after_flock",
        "before_reconcile",
        "after_reconcile",
        "before_intent_tmp_open",
        "after_intent_tmp_open",
        "before_intent_chunk_write",
        "after_intent_full_write",
        "before_intent_tmp_fsync",
        "after_intent_tmp_fsync",
        "before_intent_replace",
        "after_intent_replace",
        "before_intent_parent_fsync",
        "after_intent_parent_fsync",
        "before_ledger_open",
        "after_ledger_absent_snapshot",
        "after_ledger_open",
        "before_ledger_chunk_write",
        "after_ledger_full_write",
        "before_ledger_fsync",
        "after_ledger_fsync",
        "before_head_tmp_open",
        "after_head_tmp_open",
        "before_head_chunk_write",
        "after_head_full_write",
        "before_head_tmp_fsync",
        "after_head_tmp_fsync",
        "before_head_replace",
        "after_head_replace",
        "before_head_parent_fsync",
        "after_head_parent_fsync",
        "before_intent_unlink",
        "after_intent_unlink",
        "before_final_parent_fsync",
        "after_final_parent_fsync",
        "before_unlock",
        "after_unlock",
        "before_descriptor_close",
        "after_descriptor_close",
    ]


def test_absent_root_create_collision_is_never_adopted(tmp_path, monkeypatch):
    ledger = AvailabilityLedger(tmp_path / "contested" / "availability.jsonl")
    original_mkdir = os.mkdir

    def create_then_report_collision(name, mode=0o777, *, dir_fd=None):
        original_mkdir(name, mode, dir_fd=dir_fd)
        raise FileExistsError

    monkeypatch.setattr(os, "mkdir", create_then_report_collision)
    supported_dir_fd = set(os.supports_dir_fd)
    supported_dir_fd.discard(original_mkdir)
    supported_dir_fd.add(create_then_report_collision)
    monkeypatch.setattr(os, "supports_dir_fd", supported_dir_fd)

    with pytest.raises(StorageContainmentError) as error:
        ledger.records()

    assert error.value.code == "STORAGE_CREATE_COLLISION"
    assert error.value.component == "ledger.root"
    assert not (tmp_path / "contested" / "availability.jsonl.lock").exists()


def test_absent_canonical_lock_create_collision_is_never_adopted(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    lock_path = tmp_path / "availability.jsonl.lock"
    original_hook = ledger._hook

    def create_lock_after_absent_snapshot(name):
        original_hook(name)
        if name == "after_lock_absent_snapshot":
            lock_path.write_bytes(b"contested lock")

    ledger._hook = create_lock_after_absent_snapshot
    with pytest.raises(StorageContainmentError) as error:
        ledger.append(evidence())

    assert error.value.code == "STORAGE_CREATE_COLLISION"
    assert error.value.component == "ledger.lock"
    assert lock_path.read_bytes() == b"contested lock"
    assert not (tmp_path / "availability.jsonl").exists()
    assert not (tmp_path / "availability.jsonl.head").exists()


def test_absent_canonical_ledger_create_collision_is_never_adopted(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.records()
    ledger_path = tmp_path / "availability.jsonl"
    original_hook = ledger._hook

    def create_ledger_after_absent_snapshot(name):
        original_hook(name)
        if name == "after_ledger_absent_snapshot":
            ledger_path.write_bytes(b"contested ledger")

    ledger._hook = create_ledger_after_absent_snapshot
    with pytest.raises(StorageContainmentError) as error:
        ledger.append(evidence())

    assert error.value.code == "STORAGE_CREATE_COLLISION"
    assert error.value.component == "ledger.ledger"
    assert ledger_path.read_bytes() == b"contested ledger"
    assert not (tmp_path / "availability.jsonl.head").exists()


def test_replaced_temp_is_rejected_before_canonical_intent_install(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence())
    ledger_path = tmp_path / "availability.jsonl"
    head_path = tmp_path / "availability.jsonl.head"
    original_ledger = ledger_path.read_bytes()
    original_head = head_path.read_bytes()
    replacement = tmp_path / "replacement.txn"
    replacement.write_bytes(b"untrusted")
    original_hook = ledger._hook

    def replace_temp(name):
        original_hook(name)
        if name == "before_intent_replace":
            os.replace(replacement, tmp_path / ".availability.jsonl.txn.tmp")

    ledger._hook = replace_temp
    with pytest.raises(StorageContainmentError) as error:
        ledger.append(evidence(season=2015))

    assert error.value.code == "STORAGE_ENTRY_CHANGED"
    assert error.value.component == "ledger.txn_tmp"
    assert not (tmp_path / "availability.jsonl.txn").exists()
    assert ledger_path.read_bytes() == original_ledger
    assert head_path.read_bytes() == original_head
    ledger._hook = original_hook
    assert ledger.records() == (evidence(),)


def test_ledger_parent_replacements_keep_single_pinned_identity(tmp_path):
    root = tmp_path / "root"
    ledger = AvailabilityLedger(root / "availability.jsonl")
    ledger.append(evidence())
    for offset, replacement_at in enumerate(("after_lock_open", "before_unlock")):
        replacement = tmp_path / f"replacement-{replacement_at}"
        replacement.mkdir()
        parked = tmp_path / f"parked-{replacement_at}"
        reconciled = False
        candidate = evidence(season=2015 + offset)

        def fail_if_reconciled(parent):
            nonlocal reconciled
            reconciled = True
            pytest.fail("reconciliation must not run after parent replacement")

        original_hook = ledger._hook

        def replace_parent(
            name,
            *,
            original_hook=original_hook,
            replacement_at=replacement_at,
            parked=parked,
            replacement=replacement,
        ):
            original_hook(name)
            if name == replacement_at:
                os.replace(root, parked)
                os.replace(replacement, root)

        ledger._hook = replace_parent
        if replacement_at == "after_lock_open":
            ledger._reconcile = fail_if_reconciled
        with pytest.raises(LedgerRecoveryError, match="LEDGER_STATE_AMBIGUOUS"):
            ledger.append(candidate)
        assert reconciled is False
        ledger = AvailabilityLedger(root / "availability.jsonl")
        ledger._reconcile = AvailabilityLedger._reconcile.__get__(ledger)
        ledger.append(candidate)


@pytest.mark.parametrize("replace_at", ("after_lock_open", "after_flock"))
def test_ledger_lock_replacement_fails_before_reconciliation(tmp_path, replace_at):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence())
    replacement = tmp_path / "replacement.lock"
    replacement.write_bytes(b"replacement")
    reconciled = False
    original_hook = ledger._hook

    def fail_if_reconciled(parent):
        nonlocal reconciled
        reconciled = True
        pytest.fail("reconciliation must not run after lock replacement")

    def replace_lock(name):
        original_hook(name)
        if name == replace_at:
            os.replace(replacement, tmp_path / "availability.jsonl.lock")

    ledger._hook = replace_lock
    ledger._reconcile = fail_if_reconciled
    with pytest.raises(StorageContainmentError) as error:
        ledger.append(evidence(season=2015))
    assert error.value.code == "STORAGE_ENTRY_CHANGED"
    assert error.value.component == "ledger.lock"
    assert reconciled is False


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX flock")
def test_ledger_resources_balance_and_followup_succeeds(tmp_path, monkeypatch):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    ledger.append(evidence())
    opened: list[int] = []
    closed: list[int] = []
    flocks: list[tuple[int, int]] = []
    original_open = os.open
    original_close = os.close
    original_flock = availability_module.fcntl.flock

    def tracked_open(*args, **kwargs):
        descriptor = original_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def tracked_close(descriptor):
        closed.append(descriptor)
        return original_close(descriptor)

    def tracked_flock(descriptor, operation):
        flocks.append((descriptor, operation))
        return original_flock(descriptor, operation)

    monkeypatch.setattr(os, "open", tracked_open)
    supported_dir_fd = set(os.supports_dir_fd)
    supported_dir_fd.discard(original_open)
    supported_dir_fd.add(tracked_open)
    monkeypatch.setattr(os, "supports_dir_fd", supported_dir_fd)
    monkeypatch.setattr(os, "close", tracked_close)
    monkeypatch.setattr(availability_module.fcntl, "flock", tracked_flock)

    def assert_balanced(expected_lock):
        assert Counter(opened) == Counter(closed)
        assert len(flocks) == 2
        assert flocks[0][1] == expected_lock
        assert flocks[1] == (flocks[0][0], availability_module.fcntl.LOCK_UN)

    replacement = tmp_path / "replacement.lock"
    replacement.write_bytes(b"replacement")
    original_hook = ledger._hook

    def replace_lock_during_body(name):
        original_hook(name)
        if name == "after_reconcile":
            os.replace(replacement, tmp_path / "availability.jsonl.lock")

    ledger._hook = replace_lock_during_body
    with pytest.raises(StorageContainmentError) as error:
        ledger.append(evidence(season=2015))
    assert error.value.code == "STORAGE_ENTRY_CHANGED"
    assert error.value.component == "ledger.lock"
    assert_balanced(availability_module.fcntl.LOCK_EX)

    opened.clear()
    closed.clear()
    flocks.clear()
    ledger._hook = original_hook
    ledger.append(evidence(season=2016))
    assert_balanced(availability_module.fcntl.LOCK_EX)
    assert {record.evidence_id for record in ledger.records()} == {
        evidence().evidence_id,
        evidence(season=2015).evidence_id,
        evidence(season=2016).evidence_id,
    }


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX flock")
def test_parent_final_drift_releases_resources_and_allows_followup(tmp_path, monkeypatch):
    root = tmp_path / "root"
    ledger = AvailabilityLedger(root / "availability.jsonl")
    ledger.append(evidence())
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    parked = tmp_path / "parked"
    opened: list[int] = []
    closed: list[int] = []
    flocks: list[tuple[int, int]] = []
    seen: list[str] = []
    original_open = os.open
    original_close = os.close
    original_flock = availability_module.fcntl.flock

    def tracked_open(*args, **kwargs):
        descriptor = original_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def tracked_close(descriptor):
        closed.append(descriptor)
        return original_close(descriptor)

    def tracked_flock(descriptor, operation):
        flocks.append((descriptor, operation))
        return original_flock(descriptor, operation)

    def replace_parent_after_operation(name):
        seen.append(name)
        if name == "after_reconcile":
            os.replace(root, parked)
            os.replace(replacement, root)
            raise RuntimeError("primary operation failure")

    monkeypatch.setattr(os, "open", tracked_open)
    supported_dir_fd = set(os.supports_dir_fd)
    supported_dir_fd.discard(original_open)
    supported_dir_fd.add(tracked_open)
    monkeypatch.setattr(os, "supports_dir_fd", supported_dir_fd)
    monkeypatch.setattr(os, "close", tracked_close)
    monkeypatch.setattr(availability_module.fcntl, "flock", tracked_flock)
    ledger._hook = replace_parent_after_operation

    with pytest.raises(RuntimeError, match="primary operation failure") as error:
        ledger.append(evidence(season=2015))

    assert any("final storage drift" in note for note in error.value.__notes__)
    assert Counter(opened) == Counter(closed)
    assert len(flocks) == 2
    assert flocks[0][1] == availability_module.fcntl.LOCK_EX
    assert flocks[1] == (flocks[0][0], availability_module.fcntl.LOCK_UN)
    assert {"after_unlock", "before_descriptor_close", "after_descriptor_close"} <= set(seen)

    opened.clear()
    closed.clear()
    flocks.clear()
    resumed = AvailabilityLedger(root / "availability.jsonl")
    resumed.append(evidence(season=2015))
    assert resumed.records() == (evidence(season=2015),)
    assert Counter(opened) == Counter(closed)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlink semantics")
def test_ledger_rejects_symlinked_control_component(tmp_path):
    external = tmp_path / "external"
    external.write_bytes(b"not a lock")
    (tmp_path / "availability.jsonl.lock").symlink_to(external)
    with pytest.raises(StorageContainmentError) as error:
        AvailabilityLedger(tmp_path / "availability.jsonl").records()
    assert error.value.code == "STORAGE_ENTRY_TYPE_INVALID"
    assert error.value.component == "ledger.lock"


@pytest.mark.skipif(os.name != "posix", reason="capability simulation is POSIX-only")
@pytest.mark.parametrize(
    ("attribute", "capability"),
    (
        ("O_NOFOLLOW", "os.O_NOFOLLOW"),
        ("O_DIRECTORY", "os.O_DIRECTORY"),
        ("ftruncate", "os.ftruncate"),
    ),
)
def test_availability_missing_required_primitive_fails_before_root_access(
    tmp_path, monkeypatch, attribute, capability
):
    ledger = AvailabilityLedger(tmp_path / "uncreated" / "availability.jsonl")
    monkeypatch.delattr(os, attribute)
    with pytest.raises(StorageCapabilityError) as error:
        ledger.records()
    assert error.value.capability == capability
    assert not ledger._root.exists()


def test_readme_documents_ledger_durability_contract():
    readme = (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
    assert "AvailabilityLedger" in readme
    assert "STORAGE_CAPABILITY_UNAVAILABLE" in readme
    assert "quiesce" in readme
    assert "혼합 버전" in readme
    assert "downgrade" in readme


def test_quiesced_preflight_rejects_legacy_random_head_temp(tmp_path):
    ledger = AvailabilityLedger(tmp_path / "availability.jsonl")
    (tmp_path / ".availability.jsonl.head.random").write_bytes(b"legacy")
    with pytest.raises(LedgerRecoveryError, match="LEDGER_STATE_AMBIGUOUS"):
        ledger.records()


def test_rollout_documentation_requires_quiescence_and_no_downgrade():
    readme = (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
    assert "모든 reader·writer를 quiesce" in readme
    assert "혼합 버전 프로세스는 지원하지 않으며" in readme
    assert "rolling upgrade/downgrade" in readme


def test_availability_missing_capability_fails_before_root_access(tmp_path, monkeypatch):
    ledger = AvailabilityLedger(tmp_path / "uncreated" / "availability.jsonl")
    monkeypatch.delattr(os, "fsync")
    with pytest.raises(StorageCapabilityError) as error:
        ledger.records()
    assert error.value.capability == "os.fsync"
    assert not ledger._root.exists()


def test_availability_windows_fails_before_root_access(tmp_path, monkeypatch):
    ledger = AvailabilityLedger(tmp_path / "uncreated" / "availability.jsonl")
    monkeypatch.setattr(os, "name", "nt")
    with pytest.raises(StorageCapabilityError) as error:
        ledger.records()
    assert str(error.value) == "STORAGE_CAPABILITY_UNAVAILABLE capability=posix"
    assert not ledger._root.exists()
