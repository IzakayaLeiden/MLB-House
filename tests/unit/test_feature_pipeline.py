import datetime

import pytest

import mlb_predictor.features.pipeline as pipeline_module
from mlb_predictor.features.context import ContextFeatures
from mlb_predictor.features.pipeline import FEATURE_NAMES_BY_BUNDLE, FeaturePipeline
from mlb_predictor.features.starter import StarterFeatures
from mlb_predictor.features.team import TeamFeatures

TARGET = {
    "game_pk": 100,
    "game_type": "R",
    "season": 2025,
    "home_team_id": 1,
    "away_team_id": 2,
    "official_start_utc": datetime.datetime(2025, 6, 1, 18, tzinfo=datetime.UTC),
    "double_header": "N",
}

TEAM_NAMES = (
    "home_team_win_pct_30",
    "home_team_win_pct_30_missing",
    "home_team_run_diff_pg_30",
    "home_team_run_diff_pg_30_missing",
    "home_team_win_pct_season",
    "home_team_win_pct_season_missing",
    "away_team_win_pct_30",
    "away_team_win_pct_30_missing",
    "away_team_run_diff_pg_30",
    "away_team_run_diff_pg_30_missing",
    "away_team_win_pct_season",
    "away_team_win_pct_season_missing",
)
CONTEXT_NAMES = (
    "home_rest_days",
    "home_rest_days_missing",
    "away_rest_days",
    "away_rest_days_missing",
    "is_doubleheader",
    "is_postseason",
)
STARTER_NAMES = (
    "home_starter_era_10",
    "home_starter_era_10_missing",
    "home_starter_whip_10",
    "home_starter_whip_10_missing",
    "away_starter_era_10",
    "away_starter_era_10_missing",
    "away_starter_whip_10",
    "away_starter_whip_10_missing",
)


def test_feature_bundle_names_are_exact_and_in_component_order():
    assert FEATURE_NAMES_BY_BUNDLE == {
        "T": TEAM_NAMES,
        "TC": TEAM_NAMES + CONTEXT_NAMES,
        "TS": TEAM_NAMES + STARTER_NAMES,
        "TCS": TEAM_NAMES + CONTEXT_NAMES + STARTER_NAMES,
    }


def test_pipeline_builds_deterministic_hand_calculated_tcs_vector_and_lineage():
    pipeline = FeaturePipeline("TCS")
    first = pipeline.build(
        target=TARGET,
        team_history=[],
        starter_history=[],
        schedule=[TARGET],
        home_starter_id=None,
        away_starter_id=None,
    )
    second = pipeline.build(
        target=TARGET,
        team_history=[],
        starter_history=[],
        schedule=[TARGET],
        home_starter_id=None,
        away_starter_id=None,
    )
    expected_values = (
        0.5,
        1.0,
        0.0,
        1.0,
        0.5,
        1.0,
        0.5,
        1.0,
        0.0,
        1.0,
        0.5,
        1.0,
        3.0,
        1.0,
        3.0,
        1.0,
        0.0,
        0.0,
        4.5,
        1.0,
        1.3,
        1.0,
        4.5,
        1.0,
        1.3,
        1.0,
    )
    assert first.names == TEAM_NAMES + CONTEXT_NAMES + STARTER_NAMES
    assert first.values == expected_values
    assert tuple(first.vector) == expected_values
    assert first.dtype == "float64"
    assert first.feature_observation_ids == ()
    assert first.imputation_sources == (
        "STARTER_MISSING",
        "TEAM_ROLLING_MISSING",
        "TEAM_SEASON_MISSING",
    )
    assert first.missing_codes == (
        "STARTER_MISSING",
        "TEAM_ROLLING_MISSING",
        "TEAM_SEASON_MISSING",
    )
    assert first == second


def test_pipeline_rejects_population_snapshot_ids_from_selected_sources():
    history = [
        {
            "game_pk": pk,
            "game_type": "R",
            "team_id": 1,
            "final": True,
            "official_start_utc": TARGET["official_start_utc"] - datetime.timedelta(days=pk),
            "completed_at": TARGET["official_start_utc"] - datetime.timedelta(days=pk, hours=-3),
            "season": 2025,
            "won": True,
            "runs_scored": 5,
            "runs_allowed": 3,
            "observation_id": "population:today" if pk == 1 else f"game:{pk}",
        }
        for pk in range(1, 11)
    ]
    with pytest.raises(ValueError, match="POPULATION_SNAPSHOT_IN_MODEL_LINEAGE"):
        FeaturePipeline("T").build(
            target=TARGET,
            team_history=history,
            starter_history=[],
            schedule=[],
            home_starter_id=None,
            away_starter_id=None,
        )


@pytest.mark.parametrize(
    ("bundle", "expected_calls", "expected_codes"),
    [
        ("T", ["T", "T"], ()),
        ("TC", ["T", "T", "C"], ("CONTEXT_WARNING",)),
        ("TS", ["T", "T", "S", "S"], ("STARTER_WARNING",)),
        ("TCS", ["T", "T", "C", "S", "S"], ("CONTEXT_WARNING", "STARTER_WARNING")),
    ],
)
def test_pipeline_executes_and_reports_only_selected_components(
    monkeypatch, bundle, expected_calls, expected_codes
):
    calls = []

    def team(**_kwargs):
        calls.append("T")
        return TeamFeatures(0.5, 0.0, 0.0, 0.0, 0.5, 0.0)

    def context(**_kwargs):
        calls.append("C")
        return ContextFeatures(3.0, 0.0, 3.0, 0.0, 0.0, 0.0, ("CONTEXT_WARNING",))

    def starter(**_kwargs):
        calls.append("S")
        return StarterFeatures(4.5, 0.0, 1.3, 0.0, ("STARTER_WARNING",))

    monkeypatch.setattr(pipeline_module, "build_team_features", team)
    monkeypatch.setattr(pipeline_module, "build_context_features", context)
    monkeypatch.setattr(pipeline_module, "build_starter_features", starter)

    result = FeaturePipeline(bundle).build(
        target=TARGET,
        team_history=[],
        starter_history=[],
        schedule=[],
        home_starter_id=9,
        away_starter_id=10,
    )

    assert calls == expected_calls
    assert result.missing_codes == expected_codes


@pytest.mark.parametrize("bundle", ["T", "TC", "TS"])
def test_pipeline_never_consumes_omitted_component_inputs(bundle):
    starter_history = []
    schedule = []

    def poison():
        raise AssertionError("omitted component input was consumed")
        yield

    if bundle in {"T", "TC"}:
        starter_history = poison()
    if bundle in {"T", "TS"}:
        schedule = poison()

    FeaturePipeline(bundle).build(
        target=TARGET,
        team_history=[],
        starter_history=starter_history,
        schedule=schedule,
        home_starter_id=None,
        away_starter_id=None,
    )


def test_pipeline_validates_target_game_type_without_context():
    with pytest.raises(ValueError, match="CONTEXT_TARGET_GAME_TYPE_INVALID"):
        FeaturePipeline("T").build(
            target={**TARGET, "game_type": "S"},
            team_history=[],
            starter_history=[],
            schedule=[],
            home_starter_id=None,
            away_starter_id=None,
        )


@pytest.mark.parametrize("score", [True, 1.0, float("nan"), float("inf"), -1, "1"])
@pytest.mark.parametrize("field", ["runs_scored", "runs_allowed"])
def test_pipeline_rejects_invalid_team_scores(field, score):
    history = [
        {
            "game_pk": pk,
            "game_type": "R",
            "team_id": 1,
            "final": True,
            "official_start_utc": TARGET["official_start_utc"] - datetime.timedelta(days=pk),
            "completed_at": TARGET["official_start_utc"] - datetime.timedelta(days=pk, hours=-3),
            "season": 2025,
            "won": True,
            "runs_scored": 5,
            "runs_allowed": 3,
        }
        for pk in range(1, 11)
    ]
    history[0][field] = score

    with pytest.raises((TypeError, ValueError), match=f"TEAM_REQUIRED_FIELD_INVALID:{field}"):
        FeaturePipeline("T").build(
            target=TARGET,
            team_history=history,
            starter_history=[],
            schedule=[],
            home_starter_id=None,
            away_starter_id=None,
        )


def test_pipeline_rejects_nonfinite_final_vector(monkeypatch):
    monkeypatch.setattr(
        pipeline_module,
        "build_team_features",
        lambda **_kwargs: TeamFeatures(float("nan"), 0.0, 0.0, 0.0, 0.5, 0.0),
    )

    with pytest.raises(ValueError, match="FEATURE_VECTOR_NONFINITE"):
        FeaturePipeline("T").build(
            target=TARGET,
            team_history=[],
            starter_history=[],
            schedule=[],
            home_starter_id=None,
            away_starter_id=None,
        )
