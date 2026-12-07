"""Season projections (SCRUM-53)."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.models.season import (
    FEATURES_PATH, SeasonModel, add_placeholder_rows, load_a, neutralize, preseason_rows, season_dataset, week1_players,
)
from src.ingest.in_game_injuries import rosters_path
from src.features.team import read_schedules

needs_data = pytest.mark.skipif(not FEATURES_PATH.exists(), reason="needs the real data (run python -m src.features)")


def test_placeholder_rows_only_for_players_without_a_week1_game():
    pw = pl.DataFrame({"player_id": ["a"], "season": [2024], "week": [1], "team": ["DET"], "game_id": ["g1"],
                       "gameday": ["2024-09-08"], "opponent_team": ["LA"], "is_home": [True],
                       "left_injured": [False], "targets": [7.0]})
    players = pl.DataFrame({"player_id": ["a", "b", "c"], "player_display_name": ["A", "B", "C"],
                            "position": ["WR"] * 3, "team": ["DET", "DET", "KC"], "draft_number": [1.0, 2.0, 3.0]})
    sched = pl.DataFrame({"season": [2024], "week": [1], "game_type": ["REG"], "game_id": ["g1"],
                          "gameday": ["2024-09-08"], "home_team": ["DET"], "away_team": ["LA"]})
    out = add_placeholder_rows(pw, players, sched, 2024).sort("player_id")
    assert out["player_id"].to_list() == ["a", "b"]  # c's team (KC) has a Week 1 bye here: no row
    assert out.filter(pl.col("player_id") == "b")["targets"].item() is None  # blank stats, never invented
    assert out.filter(pl.col("player_id") == "b")["game_id"].item() == "g1"


def test_neutralize_copies_a_typical_week1_row():
    train = pl.DataFrame({"week": [1, 1, 5], "opp_pass_epa_l5": [None, None, 0.3], "opp_pass_epa_prev": [0.1, 0.3, 9.0],
                          "is_home": [True, False, True], "targets_l3": [None, None, 5.0]})
    rows = pl.DataFrame({"player_id": ["x"], "season": [2024], "week": [1], "opp_pass_epa_l5": [None],
                         "opp_pass_epa_prev": [0.9], "is_home": [True], "targets_l3": [None]}, schema_overrides={"opp_pass_epa_l5": pl.Float64, "targets_l3": pl.Float64})
    out = neutralize(rows, train)
    assert out["opp_pass_epa_l5"].item() is None             # blank in Week 1 training rows -> stays blank
    assert out["opp_pass_epa_prev"].item() == pytest.approx(0.2)  # Week 1 average only (not the week-5 9.0)
    assert out["is_home"].item() == pytest.approx(0.5)       # a number, not True
    assert out["targets_l3"].item() is None                   # player inputs untouched


def test_season_target_is_zero_when_he_never_played_and_lags_line_up():
    a_rows = pl.DataFrame({"player_id": ["star", "backup"], "player_display_name": ["S", "B"], "position": ["QB", "QB"],
                           "team": ["BUF", "BUF"], "season": [2024, 2024], "draft_number": [7.0, None],
                           "a_ppg": [20.0, 15.0], "a_exp_games": [15.0, 15.0], "a_season": [300.0, 225.0]})
    from src.models.season import ROW_INPUTS
    for c in ROW_INPUTS:
        a_rows = a_rows.with_columns(pl.lit(0.0).alias(c))
    pw = pl.DataFrame({"player_id": ["star"] * 3 + ["backup"], "season": [2023, 2023, 2024, 2023],
                       "week": [1, 2, 1, 3], "fantasy_points_ppr": [20.0, 30.0, 22.0, 4.0]})
    sched = pl.DataFrame({"season": [2024], "week": [1], "game_type": ["REG"], "home_qb_id": ["star"], "away_qb_id": ["x"]})
    d = season_dataset(a_rows, pw, sched).sort("player_id")
    assert d["actual"].to_list() == [0.0, 22.0]       # backup never played in 2024 -> 0, not dropped
    assert d["ppg_last"].to_list() == [4.0, 25.0] and d["games_last"].to_list() == [1, 2]
    assert d["week1_starter"].to_list() == [0.0, 1.0]
    assert d["naive"].to_list() == [68.0, 425.0]


def test_season_model_learns_and_never_goes_negative():
    rng = np.random.default_rng(0)
    n = 400
    df = pl.DataFrame({"position": rng.choice(["QB", "RB", "WR", "TE"], n), "a_ppg": rng.uniform(0, 20, n),
                       "games_last": rng.integers(0, 18, n).astype(float)})
    df = df.with_columns(actual=pl.col("a_ppg") * pl.col("games_last"), player_id=pl.lit("p"), season=pl.lit(2022))
    pred = SeasonModel().fit(df).predict(df)
    assert pred.min() >= 0
    assert np.corrcoef(pred, df["actual"].to_numpy())[0, 1] > 0.9


def test_backtests_still_refuse_2025_without_the_switch():
    # v2 (after the 2026-11-18 final exam): the 2026 board trains on 2025, but the dev backtests
    # must never pick up 2025 by accident: re-runs on it are deliberate and labelled "seen data".
    import src.backtest.vs_consensus as vc
    from src.backtest.harness import run
    assert 2025 not in vc.SEASONS
    with pytest.raises(ValueError, match="final exam"):
        run(None, pl.DataFrame(), [2025])


@needs_data
def test_preseason_rows_match_the_real_week1_rows():
    players = week1_players(pl.read_parquet(rosters_path(2023)), 2023)
    rows = preseason_rows(2023, players)
    real = pl.read_parquet(FEATURES_PATH).filter(pl.col("season") == 2023, pl.col("week") == 1)
    both = rows.join(real, on="player_id", suffix="_real")
    assert both.height > 300
    for c in [c for c in real.columns if c not in ("player_id",) and not c.startswith("y_")]:
        a, b = both[c], both[f"{c}_real"]
        same = (a == b) | (a.is_null() & b.is_null())
        if a.dtype.is_float():
            same = same | ((a - b).abs() < 1e-9)
        assert same.all(), c
    assert rows.height > both.height  # and players with no Week 1 game got rows too


@pytest.mark.skipif(not Path("data/reference/adp/fantasypros_adp_2024.csv").exists() or not rosters_path(2024).exists(),
                    reason="needs ADP files + 2024 rosters (python -m src.ingest)")
def test_adp_inputs_rank_within_position_from_the_pre_draft_file():
    from src.models.season import adp_inputs
    a = adp_inputs([2024])
    assert a.height > 300 and a["season"].unique().to_list() == [2024]
    top = a.sort("adp").head(1)
    assert top["adp_pos_rank"].item() == 1          # the overall #1 pick is #1 at his position
    assert a["adp_pos_rank"].min() == 1 and a["player_id"].is_unique().all()


def test_16_game_seasons_are_scaled_to_17_games_for_the_target_only():
    from src.models.season import ROW_INPUTS
    a_rows = pl.DataFrame({"player_id": ["p"], "player_display_name": ["P"], "position": ["WR"], "team": ["DET"],
                           "season": [2019], "draft_number": [10.0], "a_ppg": [10.0], "a_exp_games": [15.0],
                           "a_season": [150.0]}).with_columns([pl.lit(0.0).alias(c) for c in ROW_INPUTS])
    pw = pl.DataFrame({"player_id": ["p", "p"], "season": [2018, 2019], "week": [1, 1], "fantasy_points_ppr": [16.0, 16.0]})
    sched = pl.DataFrame({"season": [2019], "week": [1], "game_type": ["REG"], "home_qb_id": ["x"], "away_qb_id": ["y"]})
    d = season_dataset(a_rows, pw, sched)
    assert d["actual"].item() == pytest.approx(17.0)    # 16 * 17/16
    assert d["ppg_last"].item() == pytest.approx(16.0)  # inputs untouched


def anchor_rows(n_top=6, seed=0):
    """ADP decides everything; the top few are close together, like the real first round."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in [2020, 2021, 2022]:
        for pos in ["QB", "RB", "WR", "TE"]:
            for r in range(1, 41):
                rows.append({"position": pos, "season": season, "adp_pos_rank": float(r), "games_last": 16.0,
                             "actual": 330 - 6 * r + rng.normal(0, 3)})
            rows.append({"position": pos, "season": season, "adp_pos_rank": None, "games_last": 2.0, "actual": 10.0})
    return pl.DataFrame(rows).with_columns(player_id=pl.lit("p"))


def test_adp_anchor_never_rewards_a_worse_rank_and_handles_undrafted():
    from src.models.season import AdpAnchor
    df = anchor_rows()
    a = AdpAnchor().fit(df)
    p = a.predict(pl.DataFrame({"position": ["WR"] * 4, "adp_pos_rank": [1.0, 2.0, 30.0, None]}))
    assert p[0] >= p[1] >= p[2]
    assert p[3] == pytest.approx(10.0)  # undrafted: the position's undrafted average


def test_anchored_model_keeps_the_market_order_at_the_top():
    df = anchor_rows()
    top = pl.DataFrame({"position": ["RB"] * 5, "adp_pos_rank": [1.0, 2.0, 3.0, 4.0, 5.0], "games_last": [16.0] * 5,
                        "player_id": ["p"] * 5, "season": [2023] * 5})
    pred = SeasonModel(anchor=True).fit(df).predict(top)
    # same stats otherwise: a worse ADP rank never projects meaningfully higher (the adjustment trees can
    # still nudge by a fraction of a point; the plain model's flip below is ~7 points)
    assert np.all(np.diff(pred) <= 0.5)
    plain = SeasonModel().fit(df).predict(top)
    assert np.any(np.diff(plain) > 0)     # the plain trees do flip neighbours here: the bug being fixed


def test_team_cap_limits_how_far_team_context_moves_a_projection():
    # team context decides everything here: a bad team (low win total) scores half as much
    rng = np.random.default_rng(1)
    rows = []
    for season in [2020, 2021, 2022]:
        for i in range(200):
            wt = float(rng.choice([5.5, 8.5, 11.5]))
            rows.append({"position": "RB", "season": season, "games_last": 16.0, "a_ppg": 15.0, "win_total": wt,
                         "actual": 240.0 * (0.5 if wt == 5.5 else 1.0) + rng.normal(0, 2), "player_id": "p"})
    df = pl.DataFrame(rows)
    bad = df.filter(pl.col("win_total") == 5.5).head(1)
    plain = SeasonModel().fit(df).predict(bad)[0]
    capped_model = SeasonModel(team_cap=0.10).fit(df)
    capped = capped_model.predict(bad)[0]
    typical = SeasonModel().fit(df).predict(bad.with_columns(win_total=pl.lit(capped_model.typical["win_total"])))[0]
    assert plain < 0.7 * typical                 # uncapped: the team signal cuts ~50%
    assert capped == pytest.approx(0.9 * typical, rel=1e-6)   # capped: at most 10%
    assert np.allclose(SeasonModel(team_cap=None).fit(df).predict(df), SeasonModel().fit(df).predict(df))


def test_season_model_drop_leaves_the_input_out():
    df = anchor_rows().with_columns(implied_total=pl.lit(20.0))
    assert "implied_total" in SeasonModel().fit(df).cols
    assert "implied_total" not in SeasonModel(drop=("implied_total",)).fit(df).cols


def test_monotone_option_stops_more_production_lowering_a_projection():
    # history where heavy-volume backs scored LESS next year (the pattern behind the Bijan cliff)
    rng = np.random.default_rng(2)
    yds = rng.uniform(30, 110, 600)
    df = pl.DataFrame({"position": ["RB"] * 600, "rushing_yards_prev": yds, "games_last": [16.0] * 600,
                       "actual": np.where(yds > 75, 180.0, 260.0) + rng.normal(0, 5, 600),
                       "player_id": ["p"] * 600, "season": [2022] * 600})
    probe = pl.DataFrame({"position": ["RB"] * 2, "rushing_yards_prev": [65.0, 90.0], "games_last": [16.0] * 2})
    plain = SeasonModel().fit(df).predict(probe)
    mono = SeasonModel(monotone=True).fit(df).predict(probe)
    assert plain[1] < plain[0] - 40          # unconstrained: more yards, ~80 fewer points
    assert mono[1] >= mono[0] - 1e-6         # constrained: more yards never projects lower


def test_market_option_is_a_weighted_average_with_the_adp_curve():
    from src.models.season import AdpAnchor
    df = anchor_rows()
    plain = SeasonModel().fit(df).predict(df)
    curve = AdpAnchor().fit(df).predict(df)
    half = SeasonModel(market=0.5).fit(df).predict(df)
    assert np.allclose(half, 0.5 * plain + 0.5 * curve)
