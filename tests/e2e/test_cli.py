import argparse
from datetime import UTC, date
from pathlib import Path

import pytest

from mlb_predictor import cli
from mlb_predictor.errors import LifecycleTerminalError
from mlb_predictor.prediction.service import ServiceResult
from mlb_predictor.presentation import PresentedPrediction


class FakeService:
    def __init__(self, result: ServiceResult) -> None:
        self.result = result
        self.calls: list[tuple[date, object]] = []

    def predict(self, selected_date: date, zone: object) -> ServiceResult:
        self.calls.append((selected_date, zone))
        return self.result


def prediction(*, warnings: tuple[str, ...] = ()) -> PresentedPrediction:
    from datetime import datetime

    return PresentedPrediction(
        game_pk=1,
        start_time=datetime(2026, 3, 8, 7, 30, tzinfo=UTC),
        away_team="Away",
        home_team="Home",
        home_win_probability=0.6,
        warnings=warnings,
        model_version="fixture-model",
        status="PREVIEW",
    )


def test_predict_help_describes_date_and_separate_roots(capsys) -> None:
    try:
        cli.main(["predict", "--help"])
    except SystemExit as error:
        assert error.code == 0
    else:
        raise AssertionError("help must exit successfully")

    captured = capsys.readouterr()
    assert captured.err == ""
    assert "YYYY-MM-DD" in captured.out
    assert "--bundle-root" in captured.out
    assert "--state-root" in captured.out
    assert "--date" not in captured.out
    assert "--timezone" not in captured.out
    assert "--config" not in captured.out


def test_predict_writes_partial_tsv_warnings_to_stderr_and_returns_service_exit(
    monkeypatch, capsys
) -> None:
    fake = FakeService(ServiceResult((prediction(),), 2, ("SLATE_INCOMPLETE",)))
    monkeypatch.setattr(cli, "build_prediction_service", lambda *args, **kwargs: fake)

    code = cli.main(["predict", "2026-03-08"])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out.splitlines()[0].split("\t") == [
        "game_pk",
        "start_time",
        "away_team",
        "home_team",
        "away_win_probability",
        "home_win_probability",
        "predicted_winner",
        "warnings",
        "model_version",
        "status",
    ]
    assert captured.out.splitlines()[1].endswith("\tfixture-model\tPREVIEW")
    assert captured.err == "SLATE_INCOMPLETE\n"
    assert fake.calls == [(date(2026, 3, 8), cli.ZoneInfo("America/New_York"))]


def test_predict_no_games_has_no_network_runtime_and_prescribed_stdout(monkeypatch, capsys) -> None:
    fake = FakeService(ServiceResult((), 0, no_games=True))
    monkeypatch.setattr(cli, "build_prediction_service", lambda *args, **kwargs: fake)

    code = cli.main(["predict", "2026-04-02"])

    captured = capsys.readouterr()
    assert code == 0
    assert (
        captured.out == "game_pk\tstart_time\taway_team\thome_team\taway_win_probability\t"
        "home_win_probability\tpredicted_winner\twarnings\tmodel_version\tstatus\nNO_GAMES\n"
    )
    assert captured.err == ""
    assert fake.calls == [(date(2026, 4, 2), cli.ZoneInfo("America/New_York"))]


@pytest.mark.parametrize(
    ("arguments", "message"),
    (
        (("--date", "2026-04-02"), "unrecognized arguments: --date 2026-04-02"),
        (("--timezone", "UTC"), "unrecognized arguments: --timezone UTC"),
        (
            ("--config", "config/train.toml"),
            "unrecognized arguments: --config config/train.toml",
        ),
    ),
)
def test_predict_rejects_deleted_options(arguments: tuple[str, str], message: str, capsys) -> None:
    code = cli.main(["predict", "2026-04-02", *arguments])

    captured = capsys.readouterr()
    assert code == 64
    assert captured.out == ""
    assert captured.err == f"mlb-predict: USAGE_ERROR: {message}\n"


def test_invalid_positional_date_is_a_stable_usage_error(capsys) -> None:
    code = cli.main(["predict", "not-a-date"])

    captured = capsys.readouterr()
    assert code == 64
    assert captured.out == ""
    assert (
        captured.err == "mlb-predict: USAGE_ERROR: argument YYYY-MM-DD: date must be YYYY-MM-DD\n"
    )


def test_predict_requires_a_positional_date(capsys) -> None:
    code = cli.main(["predict"])

    captured = capsys.readouterr()
    assert code == 64
    assert captured.out == ""
    assert (
        captured.err
        == "mlb-predict: USAGE_ERROR: the following arguments are required: YYYY-MM-DD\n"
    )


def test_predict_passes_separate_bundle_and_state_roots(monkeypatch, capsys, tmp_path) -> None:
    fake = FakeService(ServiceResult((), 0, no_games=True))
    observed = {}

    def build_service(_config, *, bundle_root, state_root):
        observed["bundle_root"] = bundle_root
        observed["state_root"] = state_root
        return fake

    monkeypatch.setattr(cli, "build_prediction_service", build_service)

    code = cli.main(
        [
            "predict",
            "2026-04-02",
            "--bundle-root",
            str(tmp_path / "bundle"),
            "--state-root",
            str(tmp_path / "state"),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.endswith("\nNO_GAMES\n")
    assert captured.err == ""
    assert observed == {
        "bundle_root": tmp_path / "bundle",
        "state_root": tmp_path / "state",
    }


def test_predict_uses_default_runtime_state_root(monkeypatch, capsys) -> None:
    fake = FakeService(ServiceResult((), 0, no_games=True))
    observed = {}

    def build_service(_config, *, bundle_root, state_root):
        observed["bundle_root"] = bundle_root
        observed["state_root"] = state_root
        return fake

    monkeypatch.setattr(cli, "build_prediction_service", build_service)

    code = cli.main(["predict", "2026-04-02"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.endswith("\nNO_GAMES\n")
    assert captured.err == ""
    assert observed == {
        "bundle_root": None,
        "state_root": Path(".mlb-predictor/runtime"),
    }
    assert fake.calls == [(date(2026, 4, 2), cli.ZoneInfo("America/New_York"))]


def test_default_prediction_fails_before_network_without_packaged_model(
    monkeypatch, capsys, tmp_path
) -> None:
    from mlb_predictor.prediction import adapters

    def no_network(*args, **kwargs):
        raise AssertionError("network client must not be constructed")

    monkeypatch.setattr(adapters, "MlbStatsClient", no_network)

    code = cli.main(["predict", "2026-04-02", "--state-root", str(tmp_path / "state")])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "mlb-predict: MODEL_RESOURCE_MISSING: no promoted model is installed\n"


def test_missing_model_failure_has_stable_stderr(monkeypatch, capsys) -> None:
    from mlb_predictor.errors import ModelUnavailableError

    monkeypatch.setattr(
        cli,
        "build_prediction_service",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ModelUnavailableError("model is unavailable")
        ),
    )

    code = cli.main(["predict", "2026-04-02"])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "mlb-predict: MODEL_RESOURCE_MISSING: model is unavailable\n"


def test_untranslated_os_error_is_an_internal_error(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "build_prediction_service",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("bundle is unreadable")),
    )

    code = cli.main(["predict", "2026-04-02"])

    captured = capsys.readouterr()
    assert code == 70
    assert captured.out == ""
    assert captured.err == "mlb-predict: INTERNAL_ERROR: internal error\n"


def test_unexpected_runtime_error_is_an_internal_error(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "build_prediction_service",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("secret detail")),
    )

    code = cli.main(["predict", "2026-04-02"])

    captured = capsys.readouterr()
    assert code == 70
    assert captured.out == ""
    assert captured.err == "mlb-predict: INTERNAL_ERROR: internal error\n"


def test_lifecycle_requires_exact_contract_flags(capsys) -> None:
    code = cli.main(["select", "--root", "run"])

    captured = capsys.readouterr()
    assert code == 64
    assert captured.out == ""
    assert captured.err == (
        "mlb-predict: USAGE_ERROR: the following arguments are required: "
        "--config, --run-id, --source-commit, --authority\n"
    )


def test_lifecycle_unavailable_authority_has_frozen_abi_and_creates_no_root(
    tmp_path, capsys
) -> None:
    root = tmp_path / "unavailable"
    code = cli.main(
        [
            "select",
            "--root",
            str(root),
            "--config",
            "config/train.toml",
            "--run-id",
            "123e4567-e89b-12d3-a456-426614174000",
            "--source-commit",
            "a" * 40,
            "--authority",
            "mhal://authority.example",
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "mlb-predict: AUTHORITY_UNAVAILABLE: AUTHORITY_UNAVAILABLE\n"
    assert not root.exists()


def test_lifecycle_terminal_receipt_failure_has_frozen_abi(monkeypatch, tmp_path, capsys) -> None:
    from mlb_predictor.modeling import lifecycle

    def terminal(*_args, **_kwargs):
        raise LifecycleTerminalError("PARITY_FAILED")

    monkeypatch.setattr(lifecycle, "run_command", terminal)
    code = cli.main(
        [
            "verify-parity",
            "--root",
            str(tmp_path),
            "--config",
            "config/train.toml",
            "--run-id",
            "123e4567-e89b-12d3-a456-426614174000",
            "--source-commit",
            "a" * 40,
            "--authority",
            "https://authority.example",
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "mlb-predict: PARITY_FAILED: PARITY_FAILED\n"


def test_lifecycle_dispatches_contract_arguments(monkeypatch, tmp_path) -> None:
    from mlb_predictor.modeling import lifecycle

    observed = {}

    def run_command(command, arguments, config):
        observed["command"] = command
        observed["arguments"] = arguments
        observed["config"] = config
        return 0

    monkeypatch.setattr(lifecycle, "run_command", run_command)
    run_id = "123e4567-e89b-12d3-a456-426614174000"
    commit = "a" * 40
    code = cli.main(
        [
            "select",
            "--root",
            str(tmp_path),
            "--config",
            "config/train.toml",
            "--run-id",
            run_id,
            "--source-commit",
            commit,
            "--authority",
            "https://authority.example",
        ]
    )

    assert code == 0
    arguments = observed["arguments"]
    assert arguments.root == tmp_path
    assert str(arguments.run_id) == run_id
    assert arguments.source_commit == commit
    assert arguments.authority == "https://authority.example"


LIFECYCLE_STAGES = (
    "audit-availability",
    "build-dataset",
    "seal-candidates",
    "select",
    "open-holdout",
    "evaluate",
    "verify-parity",
    "promote",
)


def test_public_parser_has_exactly_predict_and_eight_lifecycle_stages() -> None:
    subcommands = next(
        action
        for action in cli._parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )

    assert tuple(subcommands.choices) == ("predict", *LIFECYCLE_STAGES)


@pytest.mark.parametrize("stage", LIFECYCLE_STAGES)
def test_lifecycle_parser_dispatches_each_public_stage(monkeypatch, tmp_path, stage: str) -> None:
    observed = {}

    def dispatch(arguments, config):
        observed["arguments"] = arguments
        observed["config"] = config
        return 0

    monkeypatch.setattr(cli, "_lifecycle", dispatch)
    run_id = "123e4567-e89b-12d3-a456-426614174000"
    code = cli.main(
        [
            stage,
            "--root",
            str(tmp_path),
            "--config",
            "config/train.toml",
            "--run-id",
            run_id,
            "--source-commit",
            "a" * 40,
            "--authority",
            "https://authority.example",
        ]
    )

    assert code == 0
    assert observed["arguments"].command == stage
    assert observed["arguments"].root == tmp_path
    assert str(observed["arguments"].run_id) == run_id
    assert observed["arguments"].source_commit == "a" * 40
    assert observed["arguments"].authority == "https://authority.example"


@pytest.mark.parametrize(
    ("option", "value", "message"),
    (
        ("--run-id", "not-a-uuid", "argument --run-id: --run-id must be a UUID"),
        (
            "--source-commit",
            "abc",
            "argument --source-commit: --source-commit must be a 40-character hexadecimal commit",
        ),
        ("--authority", "not a uri", "argument --authority: --authority must be a URI"),
    ),
)
def test_lifecycle_rejects_invalid_public_contract_values(
    option: str, value: str, message: str, capsys
) -> None:
    code = cli.main(
        [
            "select",
            "--root",
            "run",
            "--config",
            "config/train.toml",
            "--run-id",
            "123e4567-e89b-12d3-a456-426614174000",
            "--source-commit",
            "a" * 40,
            "--authority",
            "https://authority.example",
            option,
            value,
        ]
    )

    captured = capsys.readouterr()
    assert code == 64
    assert captured.out == ""
    assert captured.err == f"mlb-predict: USAGE_ERROR: {message}\n"


@pytest.mark.parametrize("dependency", ("numpy", "sklearn"))
def test_lifecycle_missing_declared_training_dependency_is_an_internal_error(
    monkeypatch, dependency: str, capsys
) -> None:
    def missing_dependency(_name):
        raise ModuleNotFoundError(
            f"No module named {dependency!r}",
            name=dependency,
        )

    monkeypatch.setattr(cli.importlib, "import_module", missing_dependency)
    code = cli.main(
        [
            "select",
            "--root",
            "run",
            "--config",
            "config/train.toml",
            "--run-id",
            "123e4567-e89b-12d3-a456-426614174000",
            "--source-commit",
            "a" * 40,
            "--authority",
            "https://authority.example",
        ]
    )

    captured = capsys.readouterr()
    assert code == 70
    assert captured.out == ""
    assert captured.err == "mlb-predict: INTERNAL_ERROR: internal error\n"
