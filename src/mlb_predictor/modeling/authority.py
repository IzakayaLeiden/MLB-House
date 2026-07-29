"""Fail-closed MHAL protocol and a synthetic-only process-safe conformance fake."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows capability failure is exercised in CI.
    fcntl = None  # type: ignore[assignment]
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from .artifact import canonical_json_bytes

OFFICIAL_2025_CONTRACT_ID = "mlb-stats-2025-v1"
_SELECTION_SCHEMA = "mlb-holdout-selection-registration/v1"
_TOMBSTONE_SCHEMA = "mlb-holdout-rejection/v1"
_OPEN_SCHEMA = "mlb-holdout-open-claim/v1"
_ATTEMPT_SCHEMA = "mlb-holdout-attempt-claim/v1"
_ID_RE = re.compile(r"^[a-z][a-z0-9-]{2,127}$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class AuthorityStatus(str, Enum):
    CREATED = "created"
    EXISTS_SAME = "exists_same"
    DENIED = "denied"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class SelectionRegistration:
    contract_id: str
    lineage_id: str
    source_commit: str
    config_semantic_sha256: str
    config_canonical_sha256: str
    config_stored_sha256: str
    dataset_semantic_sha256: str
    dataset_canonical_sha256: str
    dataset_stored_sha256: str
    candidate_policy_semantic_sha256: str
    candidate_policy_canonical_sha256: str
    candidate_policy_stored_sha256: str
    selection_semantic_sha256: str
    selection_canonical_sha256: str
    selection_stored_sha256: str
    model_semantic_sha256: str
    model_canonical_sha256: str
    model_stored_sha256: str
    sealed_at: str
    first_knowledge_at: str
    policy_version: str
    approver_signatures: tuple[str, ...]
    schema_version: str = _SELECTION_SCHEMA


@dataclass(frozen=True)
class RejectionTombstone:
    contract_id: str
    lineage_id: str
    terminal_reason: str
    first_knowledge_at: str
    registered_at: str
    source_commit: str
    selection_receipt_internal_sha256: str
    selection_receipt_canonical_sha256: str
    selection_receipt_stored_sha256: str
    holdout_open_receipt_internal_sha256: str
    holdout_open_receipt_canonical_sha256: str
    holdout_open_receipt_stored_sha256: str
    holdout_acquired_receipt_internal_sha256: str
    holdout_acquired_receipt_canonical_sha256: str
    holdout_acquired_receipt_stored_sha256: str
    evaluation_receipt_internal_sha256: str
    evaluation_receipt_canonical_sha256: str
    evaluation_receipt_stored_sha256: str
    selected_model_semantic_sha256: str
    selected_model_canonical_sha256: str
    selected_model_stored_sha256: str
    evidence_vault_uri: str
    evidence_inventory_sha256: str
    import_attestation_sha256: str
    approver_ids: tuple[str, ...]
    schema_version: str = _TOMBSTONE_SCHEMA
    status: str = "REJECTED"


@dataclass(frozen=True)
class OpenClaim:
    contract_id: str
    lineage_id: str
    selection_registration_stored_sha256: str
    schema_version: str = _OPEN_SCHEMA


@dataclass(frozen=True)
class AttemptClaim:
    contract_id: str
    lineage_id: str
    attempt_id: str
    open_claim_stored_sha256: str
    schema_version: str = _ATTEMPT_SCHEMA


@dataclass(frozen=True)
class LineageState:
    contract_id: str
    lineage_id: str
    selection: SelectionRegistration | None
    tombstone: RejectionTombstone | None
    open_claim: OpenClaim | None
    attempt_claim: AttemptClaim | None


@dataclass(frozen=True)
class AuthorityResult:
    status: AuthorityStatus
    lineage_state: LineageState | None = None


class MhalAuthority(Protocol):
    def register_selection(self, request: SelectionRegistration) -> AuthorityResult: ...
    def register_rejection_tombstone(self, request: RejectionTombstone) -> AuthorityResult: ...
    def claim_open(self, request: OpenClaim) -> AuthorityResult: ...
    def claim_attempt(self, request: AttemptClaim) -> AuthorityResult: ...
    def get_lineage_state(self, contract_id: str, lineage_id: str) -> AuthorityResult: ...


class LocalMhalFake:
    """Synthetic-contract-only fake; it is never a production MHAL adapter or evidence."""

    def __init__(self, state_path: str | Path, *, available: bool = True) -> None:
        self._state_path = Path(state_path)
        self._available = available

    def register_selection(self, request: SelectionRegistration) -> AuthorityResult:
        return self._request(request, SelectionRegistration, "selection")

    def register_rejection_tombstone(self, request: RejectionTombstone) -> AuthorityResult:
        return self._request(request, RejectionTombstone, "tombstone")

    def claim_open(self, request: OpenClaim) -> AuthorityResult:
        return self._request(request, OpenClaim, "open_claim")

    def claim_attempt(self, request: AttemptClaim) -> AuthorityResult:
        return self._request(request, AttemptClaim, "attempt_claim")

    def _request(self, request: object, kind: type[Any], field: str) -> AuthorityResult:
        if type(request) is not kind or not _valid_request(request):
            return AuthorityResult(AuthorityStatus.DENIED)
        assert isinstance(
            request, (SelectionRegistration, RejectionTombstone, OpenClaim, AttemptClaim)
        )
        if not self._available:
            return AuthorityResult(AuthorityStatus.UNAVAILABLE)
        try:
            with self._locked_state() as state:
                key = _key(request.contract_id, request.lineage_id)
                entries = state.setdefault("lineages", {})
                entry = entries.setdefault(key, {})
                status = _apply(
                    entry,
                    field,
                    request,
                    contract_has_tombstone=any(
                        existing_key.startswith(request.contract_id + ":")
                        and "tombstone" in existing_entry
                        for existing_key, existing_entry in entries.items()
                    ),
                )
                result = _to_state(request.contract_id, request.lineage_id, state)
                if status is AuthorityStatus.CREATED:
                    _validated_state(state)
                    self._write_state(state)
                return AuthorityResult(status, result)
        except (OSError, ValueError, TypeError, KeyError):
            return AuthorityResult(AuthorityStatus.UNAVAILABLE)

    def get_lineage_state(self, contract_id: str, lineage_id: str) -> AuthorityResult:
        if not _valid_contract_id(contract_id) or not _valid_id(lineage_id):
            return AuthorityResult(AuthorityStatus.DENIED)
        if not self._available:
            return AuthorityResult(AuthorityStatus.UNAVAILABLE)
        try:
            with self._locked_state() as state:
                result = _to_state(contract_id, lineage_id, state)
                return AuthorityResult(
                    AuthorityStatus.EXISTS_SAME if result else AuthorityStatus.DENIED, result
                )
        except (OSError, ValueError, TypeError, KeyError):
            return AuthorityResult(AuthorityStatus.UNAVAILABLE)

    @contextmanager
    def _locked_state(self) -> Iterator[dict[str, Any]]:
        parent = self._state_path.parent
        if not parent.exists() or parent.is_symlink() or not parent.is_dir():
            raise OSError("authority state parent must be an existing real directory")
        lock_path = self._state_path.with_name(self._state_path.name + ".lock")
        if fcntl is None:
            raise OSError("POSIX file locking is unavailable")
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                temporary = self._state_path.with_name(self._state_path.name + ".tmp")
                if temporary.exists():
                    if self._state_path.exists():
                        temporary.unlink()
                        _fsync_parent(self._state_path)
                    else:
                        _load_state(temporary)
                        os.replace(temporary, self._state_path)
                        _fsync_parent(self._state_path)
                yield (
                    _load_state(self._state_path) if self._state_path.exists() else {"lineages": {}}
                )
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _write_state(self, state: Mapping[str, Any]) -> None:
        temporary = self._state_path.with_name(self._state_path.name + ".tmp")
        with temporary.open("xb") as stream:
            stream.write(canonical_json_bytes(state) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self._state_path)
        _fsync_parent(self._state_path)


def _apply(
    entry: dict[str, Any],
    field: str,
    request: Any,
    *,
    contract_has_tombstone: bool,
) -> AuthorityStatus:
    value = json.loads(canonical_json_bytes(asdict(request)))
    current = entry.get(field)
    if current is not None:
        return (
            AuthorityStatus.EXISTS_SAME
            if canonical_json_bytes(current) == canonical_json_bytes(value)
            else AuthorityStatus.DENIED
        )
    if field == "selection":
        if contract_has_tombstone:
            return AuthorityStatus.DENIED
    elif field == "tombstone":
        # A tombstone is contract-level denial: it may precede registration and blocks it later.
        pass
    elif "tombstone" in entry or "selection" not in entry:
        return AuthorityStatus.DENIED
    if field == "open_claim":
        selection = entry["selection"]
        if request.selection_registration_stored_sha256 != _stored_digest(selection):
            return AuthorityStatus.DENIED
    if field == "attempt_claim" and (
        "open_claim" not in entry
        or request.open_claim_stored_sha256 != _stored_digest(entry["open_claim"])
    ):
        return AuthorityStatus.DENIED
    entry[field] = value
    return AuthorityStatus.CREATED


def _stored_digest(value: Mapping[str, Any]) -> str:
    from hashlib import sha256

    return sha256(canonical_json_bytes(value) + b"\n").hexdigest()


def _valid_contract_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and value != OFFICIAL_2025_CONTRACT_ID
        and value.startswith("synthetic-")
        and _valid_id(value)
    )


def _valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value))


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and bool(_DIGEST_RE.fullmatch(value))


def _valid_commit(value: object) -> bool:
    return isinstance(value, str) and bool(_COMMIT_RE.fullmatch(value))


def _valid_timestamp(value: object) -> bool:
    if not isinstance(value, str) or not _TIMESTAMP_RE.fullmatch(value):
        return False
    try:
        return (
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            .replace(tzinfo=UTC)
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            == value
        )
    except ValueError:
        return False


def _valid_request(request: object) -> bool:
    if not isinstance(
        request, (SelectionRegistration, RejectionTombstone, OpenClaim, AttemptClaim)
    ):
        return False
    if not _valid_contract_id(request.contract_id) or not _valid_id(request.lineage_id):
        return False
    if isinstance(request, SelectionRegistration):
        digests = tuple(
            getattr(request, name)
            for name in request.__dataclass_fields__
            if name.endswith("_sha256")
        )
        return (
            request.schema_version == _SELECTION_SCHEMA
            and _valid_commit(request.source_commit)
            and all(_valid_digest(x) for x in digests)
            and _valid_timestamp(request.sealed_at)
            and _valid_timestamp(request.first_knowledge_at)
            and request.sealed_at < request.first_knowledge_at
            and bool(request.policy_version)
            and bool(request.approver_signatures)
            and all(isinstance(x, str) and x for x in request.approver_signatures)
        )
    if isinstance(request, RejectionTombstone):
        digests = tuple(
            getattr(request, name)
            for name in request.__dataclass_fields__
            if name.endswith("_sha256")
        )
        return (
            request.schema_version == _TOMBSTONE_SCHEMA
            and request.status == "REJECTED"
            and bool(request.terminal_reason)
            and _valid_timestamp(request.first_knowledge_at)
            and _valid_timestamp(request.registered_at)
            and _valid_commit(request.source_commit)
            and all(_valid_digest(x) for x in digests)
            and bool(request.evidence_vault_uri)
            and bool(request.approver_ids)
            and all(_valid_id(x) for x in request.approver_ids)
        )
    if isinstance(request, OpenClaim):
        return request.schema_version == _OPEN_SCHEMA and _valid_digest(
            request.selection_registration_stored_sha256
        )
    return (
        request.schema_version == _ATTEMPT_SCHEMA
        and _valid_id(request.attempt_id)
        and _valid_digest(request.open_claim_stored_sha256)
    )


def _to_state(contract_id: str, lineage_id: str, state: Mapping[str, Any]) -> LineageState | None:
    entry = state["lineages"].get(_key(contract_id, lineage_id))
    if entry is None:
        return None
    return LineageState(
        contract_id,
        lineage_id,
        _record(SelectionRegistration, entry.get("selection")),
        _record(RejectionTombstone, entry.get("tombstone")),
        _record(OpenClaim, entry.get("open_claim")),
        _record(AttemptClaim, entry.get("attempt_claim")),
    )


def _record(kind: type[Any], value: Any) -> Any | None:
    if value is None:
        return None
    fields = dict(value)
    if kind is SelectionRegistration:
        fields["approver_signatures"] = tuple(fields["approver_signatures"])
    elif kind is RejectionTombstone:
        fields["approver_ids"] = tuple(fields["approver_ids"])
    return kind(**fields)


def _key(contract_id: str, lineage_id: str) -> str:
    return contract_id + ":" + lineage_id


def _validated_state(value: object) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or set(value) != {"lineages"}
        or not isinstance(value["lineages"], dict)
    ):
        raise ValueError("invalid fake authority state")
    for key, entry in value["lineages"].items():
        if (
            not isinstance(key, str)
            or not isinstance(entry, dict)
            or not entry
            or not set(entry).issubset({"selection", "tombstone", "open_claim", "attempt_claim"})
        ):
            raise ValueError("invalid fake authority lineage")
        records = {
            "selection": SelectionRegistration,
            "tombstone": RejectionTombstone,
            "open_claim": OpenClaim,
            "attempt_claim": AttemptClaim,
        }
        for field, kind in records.items():
            if field in entry:
                request = kind(**entry[field])
                if (
                    not _valid_request(request)
                    or _key(request.contract_id, request.lineage_id) != key
                ):
                    raise ValueError("invalid fake authority record")
        if "open_claim" in entry and "selection" not in entry:
            raise ValueError("invalid fake authority open claim")
        if "attempt_claim" in entry and "open_claim" not in entry:
            raise ValueError("invalid fake authority attempt claim")
    return value


def _load_state(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    value = json.loads(payload)
    if payload != canonical_json_bytes(value) + b"\n":
        raise ValueError("fake authority state is not canonical")
    return _validated_state(value)


def _fsync_parent(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
