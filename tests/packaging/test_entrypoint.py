from importlib.metadata import entry_points

from mlb_predictor import cli
from mlb_predictor.prediction.service import ServiceResult


def test_installed_console_entrypoint_loads_and_runs_fixture_without_network(
    monkeypatch, capsys
) -> None:
    entrypoint = next(
        point for point in entry_points(group="console_scripts") if point.name == "mlb-predict"
    )
    assert entrypoint.value == "mlb_predictor.cli:main"
    assert entrypoint.load() is cli.main

    class FixtureService:
        def predict(self, selected_date, zone):
            return ServiceResult((), 0, no_games=True)

    monkeypatch.setattr(cli, "build_prediction_service", lambda config: FixtureService())

    code = entrypoint.load()(["predict", "--date", "2026-04-02", "--timezone", "UTC"])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.endswith("\nNO_GAMES\n")
    assert captured.err == ""
