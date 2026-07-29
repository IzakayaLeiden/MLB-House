import datetime

import pytest

from mlb_predictor.features.context import build_context_features, doubleheader_value, rest_days


def scheduled(pk, *, game_type="R", start=None, home=1, away=2, game_number=1, double_header=None):
    return {
        "game_pk": pk,
        "game_type": game_type,
        "home_team_id": home,
        "away_team_id": away,
        "official_start_utc": start or datetime.datetime(2025, 6, 1, 18, tzinfo=datetime.UTC),
        "game_number": game_number,
        "double_header": double_header,
    }


def prior(pk, *, team_id=1, game_type="R", start=None):
    start = start or datetime.datetime(2025, 3, 9, 4, tzinfo=datetime.UTC)
    return {
        "game_pk": pk,
        "game_type": game_type,
        "team_id": team_id,
        "final": True,
        "official_start_utc": start,
        "completed_at": start + datetime.timedelta(hours=3),
    }


def test_rest_days_use_new_york_dates_across_dst_boundary():
    # 2025-03-09 04:00Z is March 8 in New York; 2025-03-10 04:00Z is March 10.
    target = datetime.datetime(2025, 3, 10, 4, tzinfo=datetime.UTC)
    assert rest_days(team_id=1, target_start_utc=target, history=[prior(1)]) == (1.0, 0.0)


@pytest.mark.parametrize("game_type", ["R", "F", "D", "L", "W"])
def test_context_accepts_all_supported_target_game_types(game_type):
    target = scheduled(1, game_type=game_type, double_header="N")
    context = build_context_features(target=target, team_history=[], schedule=[target])
    assert context.is_postseason == float(game_type != "R")


@pytest.mark.parametrize("game_type", ["S", "E", "A"])
def test_context_rejects_excluded_target_game_types(game_type):
    target = scheduled(1, game_type=game_type, double_header="N")
    with pytest.raises(ValueError, match="CONTEXT_TARGET_GAME_TYPE_INVALID"):
        build_context_features(target=target, team_history=[], schedule=[target])


def test_explicit_doubleheader_value_takes_precedence_without_siblings():
    target = scheduled(1, double_header="Y")
    assert doubleheader_value(target=target, schedule=[target]) == (1.0, ())


def test_explicit_doubleheader_contradiction_with_numbered_siblings_is_fatal():
    target = scheduled(1, double_header="N", game_number=1)
    sibling = scheduled(2, game_number=2)
    with pytest.raises(ValueError, match="CONTEXT_DOUBLEHEADER_CONTRADICTION"):
        doubleheader_value(target=target, schedule=[target, sibling])


def test_excluded_schedule_siblings_do_not_create_a_doubleheader():
    target = scheduled(1, game_number=1)
    excluded_sibling = scheduled(2, game_type="S", game_number=2)
    assert doubleheader_value(target=target, schedule=[target, excluded_sibling], live=True) == (
        0.0,
        ("CONTEXT_DOUBLEHEADER_MISSING",),
    )
