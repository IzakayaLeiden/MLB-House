from importlib import resources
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

    monkeypatch.setattr(cli, "build_prediction_service", lambda *args, **kwargs: FixtureService())

    monkeypatch.setattr(cli.sys, "argv", ["mlb-predict", "predict", "2026-04-02"])
    code = entrypoint.load()()

    captured = capsys.readouterr()
    assert code == 0
    assert (
        captured.out
        == "game_pk\tstart_time\taway_team\thome_team\taway_win_probability\thome_win_probability\tpredicted_winner\twarnings\tmodel_version\tstatus\nNO_GAMES\n"
    )
    assert captured.err == ""


def test_installed_package_contains_no_reserved_model_path() -> None:
    model_path = resources.files("mlb_predictor").joinpath("resources", "model")
    assert not model_path.is_dir()
    assert not model_path.is_file()
