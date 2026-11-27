"""Defense rating (src/features/defense_rating.py): uses only earlier games, adjusts for the offense, blends seasons."""

import polars as pl
import pytest

from src.features.defense_rating import K, REGRESS, defense_ratings


def schedule(weeks, season=2024):
    """Round robin-ish: D plays A, B, C... one per week; nobody else matters."""
    rows = []
    for w, off in weeks:
        rows.append({"game_id": f"{season}_{w}_{off}_D", "season": season, "week": w, "home_team": "D", "away_team": off})
    return pl.DataFrame(rows)


def player_weeks(games, season=2024):
    """games: list of (week, offense, wr_actual, wr_expected). One WR per offense per game."""
    return pl.DataFrame([{"game_id": f"{season}_{w}_{off}_D", "season": season, "week": w, "position": "WR",
                          "opponent_team": "D", "team": off, "fantasy_points_ppr": a, "total_fantasy_points_exp": e}
                         for w, off, a, e in games])


def rating(r, week, pos="WR", team="D"):
    return r.filter((pl.col("defteam") == team) & (pl.col("week") == week) & (pl.col("position") == pos))["def_rating"][0]


def test_week_one_with_no_history_is_neutral():
    r = defense_ratings(player_weeks([(1, "A", 20, 10)]), schedule([(1, "A")]))
    assert rating(r, 1) == pytest.approx(0.0)


def test_only_earlier_games_count_and_shrink_toward_zero():
    pw = player_weeks([(1, "A", 20, 10), (2, "B", 15, 10), (3, "C", 0, 10)])
    r = defense_ratings(pw, schedule([(1, "A"), (2, "B"), (3, "C")]))
    # before week 2: one game, D allowed +10 to A (A had no history -> offense level 0): 10 / (1 + K)
    assert rating(r, 2) == pytest.approx(10 / (1 + K))
    # week 3's own game (a shutout) can't affect week 3's rating
    assert rating(r, 3) == pytest.approx((10 + 5) / (2 + K))


def test_last_season_counts_at_half_strength():
    last = player_weeks([(1, "A", 30, 10)], season=2023)        # D allowed +20 last season
    pw = pl.concat([last, player_weeks([(1, "B", 10, 10)])])
    sched = pl.concat([schedule([(1, "A")], season=2023), schedule([(1, "B")])])
    r = defense_ratings(pw, sched).filter(pl.col("season") == 2024)
    assert rating(r, 1) == pytest.approx(K * REGRESS * 20 / K)   # prior only: half of last season's +20
