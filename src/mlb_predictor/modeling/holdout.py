"""One-way candidate-to-promotion lifecycle for the 2025 holdout."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .artifact import ArtifactError, Receipt


class LifecycleState(str, Enum):
    SEALED = "SEALED"
    SELECTED = "SELECTED"
    HOLDOUT_OPENED = "HOLDOUT_OPENED"
    HOLDOUT_ACQUISITION_ATTEMPTED = "HOLDOUT_ACQUISITION_ATTEMPTED"
    HOLDOUT_ACQUIRED = "HOLDOUT_ACQUIRED"
    EVALUATED = "EVALUATED"
    PARITY_VERIFIED = "PARITY_VERIFIED"
    PROMOTED = "PROMOTED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class HoldoutCapability:
    receipt_sha256: str
    season: int = 2025


@dataclass(frozen=True)
class Lifecycle:
    receipt: Receipt
    successful_holdout_reads: int = 0

    @property
    def state(self) -> LifecycleState:
        try:
            return LifecycleState(self.receipt.state)
        except ValueError as error:
            raise ArtifactError("unknown lifecycle state") from error

    @classmethod
    def sealed(cls, payload: Mapping[str, Any]) -> Lifecycle:
        return cls(
            Receipt.create(
                state=LifecycleState.SEALED.value, predecessor_sha256=None, payload=payload
            )
        )

    @classmethod
    def from_receipt(
        cls, document: Mapping[str, Any], *, successful_holdout_reads: int = 0
    ) -> Lifecycle:
        if successful_holdout_reads < 0:
            raise ArtifactError("negative holdout read count")
        return cls(Receipt.parse(document), successful_holdout_reads)

    def select(self, payload: Mapping[str, Any]) -> Lifecycle:
        return self._transition(LifecycleState.SEALED, LifecycleState.SELECTED, payload)

    def open_holdout(self, payload: Mapping[str, Any]) -> tuple[Lifecycle, HoldoutCapability]:
        if self.successful_holdout_reads != 0:
            raise ArtifactError("holdout has already been read")
        result = self._transition(LifecycleState.SELECTED, LifecycleState.HOLDOUT_OPENED, payload)
        return result, HoldoutCapability(result.receipt.sha256)

    def attempt_acquisition(
        self, capability: HoldoutCapability, payload: Mapping[str, Any]
    ) -> Lifecycle:
        self._require_capability(capability)
        if self.successful_holdout_reads != 0:
            raise ArtifactError("holdout has already been read")
        body = dict(payload)
        body["holdout_opened_sha256"] = self.receipt.sha256
        return self._transition(
            LifecycleState.HOLDOUT_OPENED,
            LifecycleState.HOLDOUT_ACQUISITION_ATTEMPTED,
            body,
        )

    def record_acquisition(
        self, capability: HoldoutCapability, payload: Mapping[str, Any]
    ) -> Lifecycle:
        if self.state != LifecycleState.HOLDOUT_ACQUISITION_ATTEMPTED:
            raise ArtifactError("holdout acquisition was not attempted")
        if capability.season != 2025 or capability.receipt_sha256 != self.receipt.payload.get(
            "holdout_opened_sha256"
        ):
            raise ArtifactError("invalid holdout capability")
        return self._transition(
            LifecycleState.HOLDOUT_ACQUISITION_ATTEMPTED,
            LifecycleState.HOLDOUT_ACQUIRED,
            payload,
            reads=1,
        )

    def evaluate(self, payload: Mapping[str, Any]) -> Lifecycle:
        return self._transition(LifecycleState.HOLDOUT_ACQUIRED, LifecycleState.EVALUATED, payload)

    def verify_parity(self, payload: Mapping[str, Any]) -> Lifecycle:
        return self._transition(LifecycleState.EVALUATED, LifecycleState.PARITY_VERIFIED, payload)

    def promote(self, payload: Mapping[str, Any]) -> Lifecycle:
        return self._transition(LifecycleState.PARITY_VERIFIED, LifecycleState.PROMOTED, payload)

    def reject(self, reason: str, payload: Mapping[str, Any] | None = None) -> Lifecycle:
        if self.state in (LifecycleState.PROMOTED, LifecycleState.REJECTED):
            raise ArtifactError("terminal lifecycle cannot be rejected")
        if not reason:
            raise ArtifactError("rejection reason required")
        body = dict(payload or {})
        body["reason"] = reason
        return Lifecycle(
            Receipt.create(
                state=LifecycleState.REJECTED.value,
                predecessor_sha256=self.receipt.sha256,
                payload=body,
            ),
            self.successful_holdout_reads,
        )

    def _transition(
        self,
        expected: LifecycleState,
        target: LifecycleState,
        payload: Mapping[str, Any],
        *,
        reads: int | None = None,
    ) -> Lifecycle:
        if self.state == LifecycleState.REJECTED:
            raise ArtifactError("rejected lifecycle is terminal")
        if self.state != expected:
            raise ArtifactError(
                f"invalid lifecycle transition {self.state.value} -> {target.value}"
            )
        return Lifecycle(
            Receipt.create(
                state=target.value, predecessor_sha256=self.receipt.sha256, payload=dict(payload)
            ),
            self.successful_holdout_reads if reads is None else reads,
        )

    def _require_capability(self, capability: HoldoutCapability) -> None:
        if self.state != LifecycleState.HOLDOUT_OPENED:
            raise ArtifactError("holdout is not open")
        if capability.season != 2025 or capability.receipt_sha256 != self.receipt.sha256:
            raise ArtifactError("invalid holdout capability")
