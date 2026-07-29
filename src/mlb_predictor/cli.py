"""Command line surface for the deterministic MLB predictor."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Never
from urllib.parse import urlparse
from uuid import UUID
from zoneinfo import ZoneInfo

from .config import PredictorConfig, load_config
from .errors import MlbPredictorError
from .prediction.service import PredictionService
from .presentation import write_no_games, write_predictions


class CliUsageError(MlbPredictorError):
    """A command-line invocation does not meet the public CLI contract."""

    code = "USAGE_ERROR"


class _Parser(argparse.ArgumentParser):
    """Argument parser that reports usage failures through the stable CLI format."""

    def error(self, message: str) -> Never:
        raise CliUsageError(message)


def build_prediction_service(
    config: PredictorConfig,
    *,
    bundle_root: Path | None = None,
    state_root: Path = Path(".mlb-predictor/runtime"),
) -> PredictionService:
    """Build the fail-closed promoted prediction runtime."""
    from .prediction.adapters import build_runtime_adapter

    return PredictionService(
        build_runtime_adapter(config, bundle_root=bundle_root, state_root=state_root)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    try:
        arguments = parser.parse_args(argv)
        config = (
            load_config(arguments.config) if arguments.command != "predict" else PredictorConfig()
        )
        if arguments.command == "predict":
            return _predict(arguments, config)
        return _lifecycle(arguments, config)
    except CliUsageError as error:
        _write_error(error)
        return 64
    except MlbPredictorError as error:
        _write_error(error)
        return 1
    except Exception:  # noqa: BLE001 - CLI boundary converts defects to the frozen exit ABI.
        _write_error(MlbPredictorError("internal error"), code="INTERNAL_ERROR")
        return 70


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="mlb-predict", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    predict = commands.add_parser("predict", allow_abbrev=False)
    predict.add_argument("selected_date", type=_date, metavar="YYYY-MM-DD")
    predict.add_argument("--bundle-root", type=Path, metavar="PATH")
    predict.add_argument(
        "--state-root", type=Path, metavar="PATH", default=Path(".mlb-predictor/runtime")
    )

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
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--config", required=True)
        command.add_argument("--run-id", type=_run_id, required=True)
        command.add_argument("--source-commit", type=_source_commit, required=True)
        command.add_argument("--authority", type=_authority, required=True)
    return parser


def _write_error(error: MlbPredictorError, *, code: str | None = None) -> None:
    error_code = code or error.code
    print(f"mlb-predict: {error_code}: {error.safe_message}", file=sys.stderr)


def _predict(arguments: argparse.Namespace, config: PredictorConfig) -> int:
    result = build_prediction_service(
        config, bundle_root=arguments.bundle_root, state_root=arguments.state_root
    ).predict(arguments.selected_date, ZoneInfo("America/New_York"))
    if result.no_games:
        write_no_games(sys.stdout)
    else:
        write_predictions(result.rows, sys.stdout)
    for warning in result.warnings:
        print(warning, file=sys.stderr)
    return result.exit_code


def _lifecycle(arguments: argparse.Namespace, config: PredictorConfig) -> int:
    """Run a lifecycle operation through the installed implementation."""
    try:
        run_command = importlib.import_module("mlb_predictor.modeling.lifecycle").run_command
    except ModuleNotFoundError as error:
        if error.name not in {"numpy", "sklearn"}:
            raise
        raise RuntimeError("lifecycle implementation dependency is unavailable") from error
    return int(run_command(arguments.command, arguments, config))


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _run_id(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--run-id must be a UUID") from error


def _source_commit(value: str) -> str:
    if len(value) != 40 or any(character not in "0123456789abcdefABCDEF" for character in value):
        raise argparse.ArgumentTypeError(
            "--source-commit must be a 40-character hexadecimal commit"
        )
    return value.lower()


def _authority(value: str) -> str:
    parsed = urlparse(value)
    if not parsed.scheme or any(character.isspace() for character in value):
        raise argparse.ArgumentTypeError("--authority must be a URI")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
