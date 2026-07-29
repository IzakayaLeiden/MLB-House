from datetime import UTC, date

import pytest

from mlb_predictor import cli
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


def test_predict_writes_tsv_warnings_to_stderr_and_returns_service_exit(
    monkeypatch, capsys
) -> None:
    fake = FakeService(ServiceResult((prediction(),), 2, ("SLATE_INCOMPLETE",)))
    monkeypatch.setattr(cli, "build_prediction_service", lambda config: fake)

    code = cli.main(["predict", "--date", "2026-03-08", "--timezone", "America/Los_Angeles"])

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
    assert fake.calls == [(date(2026, 3, 8), cli.ZoneInfo("America/Los_Angeles"))]


def test_predict_no_games_has_no_network_runtime_and_prescribed_stdout(monkeypatch, capsys) -> None:
    fake = FakeService(ServiceResult((), 0, no_games=True))
    monkeypatch.setattr(cli, "build_prediction_service", lambda config: fake)

    code = cli.main(["predict", "--date", "2026-04-02", "--timezone", "UTC"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.endswith("\nNO_GAMES\n")
    assert captured.err == ""
    assert fake.calls == [(date(2026, 4, 2), cli.ZoneInfo("UTC"))]


def test_timezone_precedence_fallback_and_dst_date(monkeypatch, capsys) -> None:
    monkeypatch.setenv("TZ", "UTC")
    explicit, warnings = cli.resolve_timezone("America/New_York")
    assert explicit.key == "America/New_York"
    assert warnings == ()

    ambient, warnings = cli.resolve_timezone(None)
    assert ambient.key == "UTC"
    assert warnings == ()

    monkeypatch.setenv("TZ", "not/a-zone")
    fallback, warnings = cli.resolve_timezone(None)
    assert fallback.key == "UTC"
    assert warnings == ("SYSTEM_TIMEZONE_ENV_INVALID", "SYSTEM_TIMEZONE_FALLBACK_UTC")

    fake = FakeService(ServiceResult((prediction(),), 0))
    monkeypatch.setattr(cli, "build_prediction_service", lambda config: fake)
    code = cli.main(["predict", "--date", "2026-03-08", "--timezone", "America/New_York"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    assert fake.calls[0] == (date(2026, 3, 8), cli.ZoneInfo("America/New_York"))


def test_invalid_date_is_a_parser_error_on_stderr(capsys) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(["predict", "--date", "not-a-date"])

    captured = capsys.readouterr()
    assert raised.value.code == 2
    assert captured.out == ""
    assert "--date must be YYYY-MM-DD" in captured.err


def test_invalid_explicit_timezone_returns_one_on_stderr(capsys) -> None:
    code = cli.main(["predict", "--timezone", "Invalid/Zone"])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err == "invalid --timezone: Invalid/Zone\n"
