"""Domain-specific failures.  Callers may map these to CLI exit states."""

from __future__ import annotations


class MlbPredictorError(Exception):
    """Base class for all expected predictor failures."""


class StorageCapabilityError(RuntimeError, MlbPredictorError):
    """The host lacks a storage primitive required by the sealed store."""

    code = "STORAGE_CAPABILITY_UNAVAILABLE"

    def __init__(self, capability: str) -> None:
        self.capability = capability
        super().__init__(f"{self.code} capability={capability}")


class StorageContainmentError(RuntimeError, MlbPredictorError):
    """A storage operation escaped or lost its pinned namespace."""

    def __init__(self, code: str, component: str) -> None:
        self.code = code
        self.component = component
        super().__init__(f"{code} component={component}")


class ConfigurationError(MlbPredictorError):
    """Configuration is malformed or violates a sealed invariant."""


class ContractViolationError(MlbPredictorError):
    """An input violates a domain contract or crosses a namespace boundary."""


class SchemaError(ContractViolationError):
    """MLB data is unknown, incomplete where required, or internally inconsistent."""


class GameTypeError(SchemaError):
    """A game type is unknown or used outside the sealed game-type contract."""


class TimestampError(ContractViolationError):
    """A timestamp is naïve, non-UTC, or violates a cutoff invariant."""


class PopulationFeatureBoundaryError(ContractViolationError):
    """Population display metadata was used as model feature lineage."""


class AvailabilityError(MlbPredictorError):
    """Required pregame evidence is unavailable at the requested cutoff."""


class LedgerRecoveryError(ValueError, AvailabilityError):
    """The durable availability-ledger state cannot be safely reconciled."""

    def __init__(self, code: str) -> None:
        if code not in {
            "LEDGER_INTENT_INVALID",
            "LEDGER_HISTORY_TAMPERED",
            "LEDGER_STATE_AMBIGUOUS",
        }:
            raise ValueError("unknown ledger recovery code")
        self.code = code
        super().__init__(code)


class HoldoutAccessError(AvailabilityError):
    """A 2025 read was attempted without a valid holdout capability."""


class HoldoutStateError(HoldoutAccessError):
    """A holdout state transition is invalid or a terminal state was reused."""


class HoldoutRejectedError(HoldoutStateError):
    """The opened holdout failed a terminal release gate."""


class ObservationStoreError(MlbPredictorError):
    """An append-only observation store operation is invalid."""


class ArtifactError(MlbPredictorError):
    """A sealed artifact is missing, corrupt, or incompatible."""


class ModelArtifactError(ArtifactError):
    """A model artifact fails schema, hash, or numerical invariants."""


class PredictionUnavailableError(MlbPredictorError):
    """A requested prediction cannot be produced for an eligible game."""
