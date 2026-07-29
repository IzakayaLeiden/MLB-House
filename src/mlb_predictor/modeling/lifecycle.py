"""File-backed, fail-closed lifecycle command dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import PredictorConfig
from ..errors import MlbPredictorError
from . import offline
from .artifact import ArtifactError


def run_command(command: str, arguments: Any, config: PredictorConfig) -> int:
    """Run the sealed offline workflow, resolving standard artifact locations."""
    root = Path(getattr(arguments, "artifact_root", None) or ".mlb-predictor")
    standard = offline.paths(root)
    output = Path(getattr(arguments, "output", None) or standard[_output_name(command)])
    explicit = lambda name, default: Path(getattr(arguments, name, None) or default)
    if command == "audit-availability":
        return offline.audit(root, output)
    if command == "build-dataset":
        return offline.dataset(
            root, output, explicit("candidate_lock", standard["availability.json"])
        )
    if command == "seal-candidates":
        return offline.seal(
            root, output, explicit("selection", standard["dataset.json"]), config.sha256
        )
    if command == "select":
        return offline.select(
            root,
            output,
            explicit("candidate_lock", standard["candidates.json"]),
            explicit("selection", standard["dataset.json"]),
        )
    if command == "open-holdout":
        return offline.open_holdout(output, explicit("selection", standard["selection.json"]))
    if command == "evaluate":
        return offline.evaluate_holdout(
            root,
            output,
            explicit("holdout_open", standard["holdout-open.json"]),
            explicit("selection", standard["selection.json"]),
            explicit("candidate_lock", standard["dataset.json"]),
        )
    if command == "verify-parity":
        return offline.verify_parity(
            root, output, explicit("evaluation", standard["evaluation.json"])
        )
    if command == "promote":
        return offline.promote(
            root,
            output,
            explicit("parity", standard["parity.json"]),
            explicit("evaluation", standard["evaluation.json"]),
        )
    raise MlbPredictorError(f"unsupported lifecycle command: {command}")


def _output_name(command: str) -> str:
    try:
        return {
            "audit-availability": "availability.json",
            "build-dataset": "dataset.json",
            "seal-candidates": "candidates.json",
            "select": "selection.json",
            "open-holdout": "holdout-open.json",
            "evaluate": "evaluation.json",
            "verify-parity": "parity.json",
            "promote": "promoted.json",
        }[command]
    except KeyError as error:
        raise ArtifactError(f"unsupported lifecycle command: {command}") from error
