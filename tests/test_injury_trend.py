"""Injury-trend features: last week's status, change, streak, back-from-absence."""

import polars as pl

from src.features.injury_trend import build_injury_trend_features


def pw(rows):
    return pl.DataFrame(rows, schema=["player_id", "season", "week", "team"], orient="row").with_columns(
        pl.col("season", "week").cast(pl.Int32))


def inj(rows):
    return pl.DataFrame(rows, schema={"gsis_id": pl.String, "season": pl.Int32, "week": pl.Int32, "practice_code": pl.String, "report_status": pl.String}, orient="row").with_columns(
        game_type=pl.lit("REG"))


# team KC plays weeks 1, 2, 3, (bye 4), 5. Teammate T plays every game so the team weeks exist.
TEAM = [("T", 2024, w, "KC") for w in [1, 2, 3, 5]]


def features(player_games, reports):
    f = build_injury_trend_features(pw(TEAM + player_games), inj(reports))
    return {r["week"]: r for r in f.filter(pl.col("player_id") == "P").iter_rows(named=True)}


def test_healthy_player_is_all_zero():
    f = features([("P", 2024, w, "KC") for w in [1, 2, 3]], [])
    assert all(f[3][c] == 0 for c in ["inj_level", "inj_prev_level", "inj_change", "inj_streak", "inj_missed_last"])


def test_improving_player_has_negative_change():
    # DNP-listed week 2 (but played), full practice week 3
    f = features([("P", 2024, w, "KC") for w in [1, 2, 3]],
                 [("P", 2024, 2, "DNP", "Questionable"), ("P", 2024, 3, "FP", None)])
    assert f[3]["inj_level"] == 1 and f[3]["inj_prev_level"] == 3 and f[3]["inj_change"] == -2
    assert f[3]["inj_streak"] == 2


def test_returning_from_missed_game():
    # Out week 2 (no game row), back week 3 on a limited practice
    f = features([("P", 2024, 1, "KC"), ("P", 2024, 3, "KC")],
                 [("P", 2024, 2, None, "Out"), ("P", 2024, 3, "LP", "Questionable")])
    assert f[3]["inj_missed_last"] == 1
    assert f[3]["inj_prev_level"] == 3  # listed Out with no practice entry counts as did-not-practice
    assert f[1]["inj_missed_last"] == 0  # week 1 has no previous game


def test_bye_week_does_not_break_streak_or_count_as_missed():
    f = features([("P", 2024, w, "KC") for w in [3, 5]] + [("P", 2024, 1, "KC"), ("P", 2024, 2, "KC")],
                 [("P", 2024, 3, "LP", "Questionable"), ("P", 2024, 5, "LP", "Questionable")])
    assert f[5]["inj_streak"] == 2 and f[5]["inj_prev_level"] == 2
    assert f[5]["inj_missed_last"] == 0


def test_streak_resets_after_a_clean_week():
    f = features([("P", 2024, w, "KC") for w in [1, 2, 3, 5]],
                 [("P", 2024, 1, "LP", None), ("P", 2024, 3, "FP", None), ("P", 2024, 5, "FP", None)])
    assert f[3]["inj_streak"] == 1 and f[5]["inj_streak"] == 2
