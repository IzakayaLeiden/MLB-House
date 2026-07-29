"""Domain-specific failures.  Callers may map these to CLI exit states."""

from __future__ import annotations


class MlbPredictorError(Exception):
    """Base class for all expected predictor failures."""

    code = "PREDICTOR_ERROR"

    @property
    def safe_message(self) -> str:
        """Return the public, single-line description of this failure."""
        return " ".join(str(self).split()) or "operation failed"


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

    code = "CONFIG_INVALID"


class ContractViolationError(MlbPredictorError):
    """An input violates a domain contract or crosses a namespace boundary."""

    code = "CONTRACT_VIOLATION"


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

    code = "AVAILABILITY_ERROR"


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

    code = "OBSERVATION_STORE_ERROR"


class ArtifactError(MlbPredictorError):
    """A sealed artifact is missing, corrupt, or incompatible."""

    code = "ARTIFACT_CORRUPT"


class AuthorityError(MlbPredictorError):
    """A holdout authority request cannot establish required durable state."""

    code = "AUTHORITY_ERROR"


class AuthorityDeniedError(AuthorityError):
    """The authority rejected a request that must be accepted to proceed."""

    code = "AUTHORITY_DENIED"


class AuthorityUnavailableError(AuthorityError):
    """The authority could not provide a durable response."""

    code = "AUTHORITY_UNAVAILABLE"


class PredecessorMissingError(MlbPredictorError):
    """A required lifecycle predecessor receipt is unavailable."""

    code = "PREDECESSOR_MISSING"


class PredecessorMismatchError(MlbPredictorError):
    """A lifecycle predecessor receipt does not bind to this command."""

    code = "PREDECESSOR_MISMATCH"


class LifecycleTerminalError(MlbPredictorError):
    """A durably committed terminal lifecycle receipt prevents further progress."""

    _CODES = frozenset(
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

    def __init__(self, code: str) -> None:
        if code not in self._CODES:
            raise ValueError("unknown terminal lifecycle code")
        self.code = code
        super().__init__(code)


class ModelArtifactError(ArtifactError):
    """A model artifact fails schema, hash, or numerical invariants."""

    code = "MODEL_ARTIFACT_ERROR"


class ModelUnavailableError(ArtifactError):
    """No promoted model is available to the installed prediction package."""

    code = "MODEL_RESOURCE_MISSING"


class ModelResourceCorruptError(ArtifactError):
    """A configured model bundle exists but fails its sealed ABI."""

    code = "MODEL_RESOURCE_CORRUPT"


class RuntimeFailureError(MlbPredictorError):
    """A recoverable runtime failure at the CLI boundary."""

    code = "RUNTIME_ERROR"


class PredictionUnavailableError(MlbPredictorError):
    """A requested prediction cannot be produced for an eligible game."""
