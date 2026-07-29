"""File-backed, fail-closed lifecycle command dispatch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ..config import PredictorConfig
from ..errors import (
    AuthorityUnavailableError,
    LifecycleTerminalError,
    MlbPredictorError,
)
from . import offline
from .artifact import ArtifactError


def run_command(
    command: str,
    arguments: Any,
    config: PredictorConfig,
    *,
    test_context: offline.LifecycleContext | None = None,
) -> int:
    """Run the sealed offline workflow with an explicitly injected test authority."""
    root = _root(arguments)
    context = (
        _context(arguments, config)
        if test_context is None
        else (
            test_context
            if test_context.holdout_base_url is not None
            else replace(
                test_context,
                holdout_base_url=config.api.base_url,
                holdout_timeout_seconds=config.api.retry.timeout_seconds,
                historical_max_retries=config.api.retry.max_retries,
            )
        )
    )
    _reject_artifact_overrides(arguments)
    standard = offline.paths(root)
    output = standard[_output_name(command)]
    offline._require_authority_available(context)
    _storage_preflight(root)
    with offline.lifecycle_context(context):
        result = _run_stage(command, root, output, standard, config)
        if result != 0:
            raise _terminal_error(output)
        return result


def _root(arguments: Any) -> Path:
    value = getattr(arguments, "root", None)
    if value is None:
        raise ArtifactError("lifecycle root is required")
    root = Path(value)
    if root.is_symlink():
        raise ArtifactError("lifecycle root must not be a symlink")
    return root


def _context(arguments: Any, config: PredictorConfig) -> offline.LifecycleContext:
    """Production commands have no usable authority adapter in PR1."""
    del arguments, config
    raise AuthorityUnavailableError("AUTHORITY_UNAVAILABLE")


def _output_name(command: str) -> str:
    try:
        return {
            "audit-availability": "availability-audit.json",
            "build-dataset": "dataset.json",
            "seal-candidates": "candidate-lock.json",
            "select": "selection.json",
            "open-holdout": "holdout-open.json",
            "evaluate": "evaluation.json",
            "verify-parity": "parity.json",
            "promote": "promoted.json",
        }[command]
    except KeyError as error:
        raise ArtifactError(f"unsupported lifecycle command: {command}") from error


def _storage_preflight(root: Path) -> None:
    recovery = offline.recover_publication(
        root, "storage-preflight.json", operation_id="storage-preflight"
    )
    if recovery.state is not offline.PublicationState.ABSENT:
        raise ArtifactError(f"lifecycle storage preflight is not clean: {recovery.detail}")


def _reject_artifact_overrides(arguments: Any) -> None:
    for name in (
        "output",
        "candidate_lock",
        "selection",
        "holdout_open",
        "evaluation",
        "parity",
    ):
        if getattr(arguments, name, None) is not None:
            raise ArtifactError("lifecycle artifact paths are fixed under root")


def _run_stage(
    command: str,
    root: Path,
    output: Path,
    standard: dict[str, Path],
    config: PredictorConfig,
) -> int:
    if command == "audit-availability":
        return offline.audit(root, output)
    if command == "build-dataset":
        return offline.dataset(root, output, standard["availability-audit.json"])
    if command == "seal-candidates":
        return offline.seal(root, output, standard["dataset.json"], config.sha256)
    if command == "select":
        return offline.select(
            root,
            output,
            standard["candidate-lock.json"],
            standard["dataset.json"],
        )
    if command == "open-holdout":
        return offline.open_holdout(output, standard["selection.json"])
    if command == "evaluate":
        return offline.evaluate_holdout(
            root,
            output,
            standard["holdout-open.json"],
            standard["selection.json"],
            standard["dataset.json"],
        )
    if command == "verify-parity":
        return offline.verify_parity(root, output, standard["evaluation.json"])
    if command == "promote":
        return offline.promote(
            root,
            output,
            standard["parity.json"],
            standard["evaluation.json"],
        )
    raise MlbPredictorError(f"unsupported lifecycle command: {command}")


def _terminal_error(output: Path) -> LifecycleTerminalError:
    receipt = offline.Receipt.parse(offline._committed_receipt_document(output))
    reason = receipt.payload.get("reason")
    if not isinstance(reason, str):
        raise ArtifactError("terminal lifecycle receipt has no frozen reason")
    return LifecycleTerminalError(reason)
