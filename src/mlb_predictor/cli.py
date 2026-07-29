"""Command line surface for the deterministic MLB predictor."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import date, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import PredictorConfig, load_config
from .errors import MlbPredictorError
from .prediction.service import PredictionService
from .presentation import PresentedPrediction, write_no_games, write_predictions


def build_prediction_service(config: PredictorConfig) -> PredictionService:
    """Build the fail-closed promoted prediction runtime."""
    from .prediction.adapters import build_runtime_adapter

    root = os.environ.get("MLB_PREDICTOR_ARTIFACT_ROOT", ".mlb-predictor")
    return PredictionService(build_runtime_adapter(config, root))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        config = load_config(arguments.config) if arguments.config else PredictorConfig()
        if arguments.command == "predict":
            return _predict(arguments, config)
        return _lifecycle(arguments, config)
    except (MlbPredictorError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlb-predict")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict")
    _common(predict)
    predict.add_argument("--date", type=_date)
    predict.add_argument("--timezone")

    for name in (
        "audit-availability",
        "build-dataset",
        "seal-candidates",
        "select",
        "open-holdout",
        "evaluate",
        "verify-parity",
        "promote",
    ):
        command = commands.add_parser(name)
        _common(command)
        command.add_argument(
            "--output", help="immutable receipt path (defaults under --artifact-root)"
        )
        command.add_argument("--candidate-lock")
        command.add_argument("--selection")
        command.add_argument("--holdout-open")
        command.add_argument("--evaluation")
        command.add_argument("--parity")
        command.add_argument("--through-season", type=int)
        command.add_argument(
            "--artifact-root",
            default=".mlb-predictor",
            help="workflow artifact directory (default: .mlb-predictor)",
        )
    return parser


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config")


def _predict(arguments: argparse.Namespace, config: PredictorConfig) -> int:
    zone, zone_warnings = resolve_timezone(arguments.timezone)
    selected_date = arguments.date or datetime.now(zone).date()
    result = build_prediction_service(config).predict(selected_date, zone)
    if result.no_games:
        write_no_games(sys.stdout)
    else:
        rows: tuple[PresentedPrediction, ...] = tuple(
            row if not zone_warnings else _with_warnings(row, zone_warnings) for row in result.rows
        )
        write_predictions(rows, sys.stdout)
    for warning in (*zone_warnings, *result.warnings):
        print(warning, file=sys.stderr)
    return result.exit_code


def _lifecycle(arguments: argparse.Namespace, config: PredictorConfig) -> int:
    """Run a lifecycle operation through the installed implementation.

    Imports live here so the lightweight prediction wheel does not import
    training dependencies.  A missing implementation is a hard failure, never a
    successful no-op command.
    """
    try:
        from .modeling.lifecycle import run_command
    except ImportError as error:
        raise MlbPredictorError("lifecycle command implementation is unavailable") from error
    return int(run_command(arguments.command, arguments, config))


def resolve_timezone(explicit: str | None) -> tuple[ZoneInfo, tuple[str, ...]]:
    """Resolve CLI timezone with explicit > TZ > system > UTC precedence."""
    if explicit is not None:
        return _zone(explicit, "--timezone"), ()
    ambient = os.environ.get("TZ")
    if ambient:
        try:
            return _zone(ambient, "TZ"), ()
        except ValueError:
            return ZoneInfo("UTC"), ("SYSTEM_TIMEZONE_ENV_INVALID", "SYSTEM_TIMEZONE_FALLBACK_UTC")
    try:
        from tzlocal import get_localzone_name

        return _zone(get_localzone_name(), "system timezone"), ()
    except (ImportError, ValueError, ZoneInfoNotFoundError, OSError):
        return ZoneInfo("UTC"), ("SYSTEM_TIMEZONE_FALLBACK_UTC",)


def _zone(name: str, source: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as error:
        raise ValueError(f"invalid {source}: {name}") from error


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--date must be YYYY-MM-DD") from error


def _with_warnings(row: PresentedPrediction, warnings: tuple[str, ...]) -> PresentedPrediction:
    # Presentation rows are immutable dataclasses; avoid coupling timezone
    # resolution to the service or feature lineage boundary.
    from dataclasses import replace

    return replace(row, warnings=tuple(sorted({*row.warnings, *warnings})))


if __name__ == "__main__":
    raise SystemExit(main())
