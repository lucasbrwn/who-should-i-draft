"""Weekly page numbers: the blend, moved to any league's scoring (src/predict/league_view.py)."""

from datetime import datetime, timezone

import polars as pl
import pytest

from app import create_app
from src.predict.league_view import latest_run, league_projections
from src.scoring.config import PRESETS, Scoring

PPR = PRESETS["standard-ppr"].scoring


def make_run(root, stamp="20261127T120000Z", week=12):
    """A tiny saved run: a QB, a WR who is questionable, and an RB ruled out."""
    run = root / f"2026_wk{week}_{stamp}"
    run.mkdir(parents=True)
    pl.DataFrame({
        "player_id": ["qb", "wr", "rb"], "player_display_name": ["Q B", "W R", "R B"],
        "position": ["QB", "WR", "RB"], "team": ["AAA", "BBB", "CCC"], "opponent_team": ["BBB", "AAA", "DDD"],
        "game_id": ["g1", "g1", "g2"], "report_status": [None, "Questionable", "Out"],
        "p_play": [1.0, 0.5, 0.0], "proj": [20.0, 6.0, 0.0],
        "likely_low": [15.0, 0.0, None], "likely_high": [25.0, 12.0, None],
    }).write_csv(run / "all_players.csv")
    pl.DataFrame({"player_id": ["qb", "wr"], "blend": [21.0, 7.0], "blend_sources": [3, 3],
                  "espn_proj": [22.0, 8.0], "fp_pts": [21.0, 7.0]}).write_csv(run / "blend.csv")
    zeros = {"s_passing_interceptions": [0.0] * 3, "s_rushing_yards": [0.0] * 3, "s_rushing_tds": [0.0] * 3,
             "s_receiving_tds": [0.0] * 3, "s_fumbles_lost_total": [0.0] * 3}
    pl.DataFrame({"player_id": ["qb", "wr", "rb"], "s_passing_yards": [250.0, 0.0, 0.0],
                  "s_passing_tds": [2.0, 0.0, 0.0], "s_receptions": [0.0, 6.0, 3.0],
                  "s_receiving_yards": [0.0, 70.0, 20.0], **zeros}).write_csv(run / "stats.csv")
    pl.DataFrame({"game_id": ["g1", "g2"], "gameday": ["2026-11-29", "2026-11-26"], "gametime": ["13:00", "16:30"],
                  "away_team": ["AAA", "CCC"], "home_team": ["BBB", "DDD"],
                  "spread_line": [3.0, -1.0], "total_line": [44.0, 41.0]}).write_csv(run / "games.csv")
    return run


NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)  # after g2 (Thu) kicked off, before g1 (Sun)


def by_id(frame):
    return {r["player_id"]: r for r in frame.to_dicts()}


def test_ppr_league_is_exactly_the_blend(tmp_path):
    rows = by_id(league_projections(make_run(tmp_path), PPR, now=NOW))
    assert rows["qb"]["points"] == 21.0 and rows["wr"]["points"] == 7.0


def test_half_ppr_takes_half_a_point_per_expected_catch(tmp_path):
    rows = by_id(league_projections(make_run(tmp_path), Scoring(receptions=0.5), now=NOW))
    # WR: 6 catches IF he plays x 50% chance -> 3 expected catches -> -1.5
    assert rows["wr"]["points"] == pytest.approx(7.0 - 0.5 * 6 * 0.5)
    assert rows["qb"]["points"] == 21.0  # no catches, no change


def test_tenth_of_a_point_per_passing_yard(tmp_path):
    rows = by_id(league_projections(make_run(tmp_path), Scoring(passing_yards=0.1), now=NOW))
    assert rows["qb"]["points"] == pytest.approx(21.0 + (0.1 - 0.04) * 250)
    assert rows["qb"]["low"] == pytest.approx(15.0 + 15.0) and rows["qb"]["high"] == pytest.approx(40.0)


def test_ruled_out_sorted_last_and_started_games_flagged(tmp_path):
    frame = league_projections(make_run(tmp_path), PPR, now=NOW)
    assert frame["player_id"].to_list()[-1] == "rb"
    rows = by_id(frame)
    assert rows["rb"]["out"] and rows["rb"]["started"]   # Thursday game, already kicked off
    assert not rows["qb"]["started"]                    # Sunday game


def test_latest_run_needs_stats_file(tmp_path):
    make_run(tmp_path, stamp="20261126T000000Z")
    newer = make_run(tmp_path, stamp="20261127T000000Z")
    (newer / "stats.csv").unlink()  # older-format run: can't be rescored
    assert latest_run(tmp_path).name.endswith("20261126T000000Z")


@pytest.fixture
def client(tmp_path):
    make_run(tmp_path / "predictions")
    app = create_app(leagues_dir=tmp_path / "leagues", lines_provider=lambda: [],
                     predictions_dir=tmp_path / "predictions")
    (tmp_path / "leagues").mkdir()
    app.config["TESTING"] = True
    return app.test_client()


def test_weekly_page_lists_players_with_league_points(client):
    page = client.get("/weekly?league=custom&scoring.passing_yards=0.1").get_data(as_text=True)
    assert "Week 12 projections" in page
    assert ">36.0<" in page  # QB: 21 + 0.06 x 250


def test_superflex_filter_only_when_league_has_the_slot(client):
    assert 'data-pos="SUPERFLEX"' not in client.get("/weekly?league=preset:standard-ppr").get_data(as_text=True)
    assert 'data-pos="SUPERFLEX"' in client.get("/weekly?league=custom&roster.SUPERFLEX=1").get_data(as_text=True)


def test_weekly_page_without_predictions(tmp_path):
    app = create_app(leagues_dir=tmp_path, lines_provider=lambda: [], predictions_dir=tmp_path / "none")
    assert "No predictions saved yet" in app.test_client().get("/weekly").get_data(as_text=True)


def _row(pid, pos, pts, out=False, started=False):
    return {"player_id": pid, "player_display_name": pid, "position": pos, "points": pts, "out": out, "started": started}


def test_best_lineup_fills_slots_and_flags_close_calls():
    from src.predict.league_view import best_lineup
    roster = PRESETS["standard-ppr"].roster
    rows = [_row("qb", "QB", 18), _row("rb1", "RB", 15), _row("rb2", "RB", 12), _row("rb3", "RB", 11.2),
            _row("wr1", "WR", 14), _row("wr2", "WR", 13), _row("wr3", "WR", 11.5), _row("te", "TE", 9),
            _row("hurt", "WR", 30, out=True)]
    res = best_lineup(rows, roster)
    start = {s["slot"]: s["row"]["player_id"] for s in res["starters"] if s["row"]}
    assert start["QB"] == "qb" and start["FLEX"] == "wr3"          # 11.5 beats rb3 11.2
    assert "hurt" not in start.values()                          # ruled out never starts
    bench = {b["row"]["player_id"]: b["close"] for b in res["bench"]}
    assert bench["rb3"] is not None                              # 11.2 vs the 11.5 FLEX: close call
    assert bench["hurt"] is None
    assert res["kdst"] == ["K", "DST"]


def test_no_close_call_once_a_game_kicked_off():
    from src.predict.league_view import best_lineup
    roster = PRESETS["standard-ppr"].roster
    rows = [_row("rb1", "RB", 15), _row("rb2", "RB", 12), _row("rb3", "RB", 11.9, started=True)]
    res = best_lineup(rows, roster)
    assert all(b["close"] is None for b in res["bench"])


def test_lineup_page_shows_my_starters(client):
    page = client.get("/lineup?league=preset:standard-ppr&p=qb&p=wr").get_data(as_text=True)
    assert "who should I start?" in page and "Q B" in page and "W R" in page


def test_season_leaders_scores_games_with_league_rules(tmp_path):
    import polars as pl
    from src.predict.season_stats import STAT_COLS, leaders
    zero = {c: [0.0] * 3 for c in STAT_COLS}
    zero.update(receptions=[5.0, 0.0, 2.0], receiving_yards=[50.0, 0.0, 30.0], passing_yards=[0.0, 300.0, 0.0])
    pl.DataFrame({"player_id": ["w", "q", "w"], "player_display_name": ["W", "Q", "W"], "position": ["WR", "QB", "WR"],
                  "week": [1, 1, 2], "team": ["A", "B", "A"], "offense_pct": [0.8, 1.0, 0.6],
                  "headshot_url": [None, None, None], **zero}).write_csv(tmp_path / "s.csv")
    ppr = {r["player_id"]: r for r in leaders(tmp_path / "s.csv", PPR).to_dicts()}
    assert ppr["w"]["points"] == pytest.approx(7 + 8) and ppr["w"]["games"] == 2 and ppr["w"]["ppg"] == pytest.approx(7.5)
    assert ppr["q"]["points"] == pytest.approx(12) and ppr["w"]["overall"] == 1
    tenth = {r["player_id"]: r for r in leaders(tmp_path / "s.csv", Scoring(passing_yards=0.1)).to_dicts()}
    assert tenth["q"]["points"] == pytest.approx(30) and tenth["q"]["overall"] == 1   # league rules reorder
    assert tenth["q"]["pos_rank"] == 1 and tenth["w"]["pos_rank"] == 1
