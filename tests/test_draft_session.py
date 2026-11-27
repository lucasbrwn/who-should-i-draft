"""Draft room logic (src/draft/session.py) and pages (app/draft_routes.py)."""

import re
from functools import partial

import pytest

import app.draft_routes as routes
from app import create_app
from src.draft.engine import Draft
from src.draft.recommender import recommend
from src.draft.session import advance, board_for, explain, my_lineup, undo_my_last, user_team
from src.scoring.config import PRESETS, LeagueConfig

CFG = LeagueConfig.from_dict(PRESETS["standard-ppr"].to_dict())
SF = LeagueConfig.from_dict(PRESETS["superflex-half-ppr"].to_dict())
FAST = partial(recommend, n_candidates=4, n_sims=10, stage2_top=0, stage2_sims=0)


@pytest.fixture(scope="module")
def pool():
    return board_for(CFG)


def test_mock_advances_to_the_user_and_stops(pool):
    board, p = pool
    d = Draft.for_league("t", CFG, user_slot=5, mock=True)
    made = advance(d, p, CFG)
    assert len(made) == 4 and d.on_clock == user_team(d)
    assert len({x.player_id for x in d.picks}) == 4   # no player taken twice


def test_manual_draft_never_auto_picks(pool):
    d = Draft.for_league("t", CFG, user_slot=5, mock=False)
    assert advance(d, pool[1], CFG) == [] and not d.picks


def test_undo_then_redo_gives_the_same_mock_picks(pool):
    board, p = pool
    d = Draft.for_league("t", CFG, user_slot=3, mock=True, )
    advance(d, p, CFG)
    d.make_pick(p.ids[50], p.names[50], p.pos[50])
    advance(d, p, CFG)
    before = [x.player_id for x in d.picks]
    removed = undo_my_last(d)
    assert removed[-1].team == user_team(d)          # back through MY pick
    assert d.on_clock == user_team(d) and len(d.picks) == 2
    d.make_pick(p.ids[50], p.names[50], p.pos[50])
    advance(d, p, CFG)
    assert [x.player_id for x in d.picks] == before  # seeded by draft + pick number


def test_full_mock_draft_finishes_with_legal_rosters(pool):
    board, p = pool
    d = Draft.for_league("t", CFG, user_slot=1, mock=True)
    while not d.is_complete:
        if d.on_clock == user_team(d):
            need = d.must_fill_kdst(d.on_clock, CFG)
            if need:
                d.make_pick(f"{need[0]}-me-{d.next_overall}", "mine", need[0])
            else:
                i = next(j for j in range(len(p.ids)) if p.ids[j] not in d.taken())
                d.make_pick(p.ids[i], p.names[i], p.pos[i])
        advance(d, p, CFG)
    for team in range(d.teams):
        positions = [x.position for x in d.roster(team)]
        assert len(positions) == CFG.roster.size
        assert positions.count("K") >= CFG.roster.K and positions.count("DST") >= CFG.roster.DST


def test_lineup_fills_superflex_with_a_qb():
    board, _ = board_for(SF)
    d = Draft.for_league("t", SF, user_slot=1, mock=False)
    qbs = board.filter(board["position"] == "QB").head(2)
    pts = dict(board.select("player_id", "points").rows())
    for pid, name in qbs.select("player_id", "player_display_name").rows():
        d.make_pick(pid, name, "QB")
        d.make_pick(f"x{d.next_overall}", "filler", "K")  # another team
        while d.on_clock != 0:
            d.make_pick(f"y{d.next_overall}", "filler", "K")
    slots = {r["slot"]: r["pick"] for r in my_lineup(d, SF, pts) if r["pick"]}
    assert slots["QB"].position == "QB" and slots["SUPERFLEX"].position == "QB"


def test_reasons_are_plain_english(pool):
    board, p = pool
    d = Draft.for_league("t", CFG, user_slot=5, mock=True)
    advance(d, p, CFG)
    recs = explain(FAST(d, p, CFG)[:3], d, board)
    assert len(recs) == 3
    assert recs[0]["reasons"][0].startswith("Projected")
    assert any("simulated drafts" in r for r in recs[0]["reasons"])
    assert any("behind the top pick" in r for r in recs[1]["reasons"])


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "recommend", FAST)
    (tmp_path / "l").mkdir()
    a = create_app(leagues_dir=tmp_path / "l", lines_provider=lambda: [], drafts_dir=tmp_path / "d")
    a.config["TESTING"] = True
    return a.test_client()


def test_draft_room_flow(client):
    r = client.post("/draft/new", data={"league": "preset-standard-ppr", "slot": "5", "mock": "1"})
    assert r.status_code == 302
    room = r.location
    page = client.get(room).get_data(as_text=True)
    assert "on the clock" in page and "Round 1 · Pick 5" in page

    recs = client.get(room + "/recommend").get_json()["recs"]
    assert len(recs) == 3 and all(x["reasons"] for x in recs)

    client.post(room + "/pick", data={"player_id": recs[0]["player_id"]})
    page = client.get(room).get_data(as_text=True)
    assert "Round 2 · Pick 8" in page                # snake: slot 5 picks 20th overall
    assert recs[0]["name"].replace("'", "&#39;") in page   # on my team

    client.post(room + "/undo")
    assert "Round 1 · Pick 5" in client.get(room).get_data(as_text=True)
    assert "Resume" in client.get("/draft").get_data(as_text=True)


def test_kicker_pick_and_bad_player(client):
    room = client.post("/draft/new", data={"league": "preset-standard-ppr", "slot": "1"}).location  # live draft
    client.post(room + "/pick", data={"kdst": "K", "name": "Tucker"})
    page = client.get(room).get_data(as_text=True)
    assert "Tucker" in page and re.search(r"Round 1 · Pick 2", page)
    client.post(room + "/pick", data={"player_id": "nobody"})
    assert "isn&#39;t on the board" in client.get(room).get_data(as_text=True)


def test_rankings_page_orders_by_points_with_position_tags(client):
    import polars as pl
    page = client.get("/rankings?league=preset:standard-ppr&view=projections").get_data(as_text=True)
    tags = re.findall(r'class="pos-tag pos-(\w+)">(\w+)</span>', page)
    pts = [float(x) for x in re.findall(r'<td class="num strong">([\d.]+)</td>', page)]
    assert len(tags) > 100 and len(pts) == len(tags)               # the page really lists the board
    assert pts == sorted(pts, reverse=True)                       # most projected points first
    first = {}
    for pos, tag in tags:
        first.setdefault(pos, tag)
    assert first == {p: f"{p}1" for p in first}                   # first of each position is XX1
    wr = [int(t[2:]) for p, t in tags if p == "WR"]
    assert wr == list(range(1, len(wr) + 1))                      # WR1, WR2, ... in order


def test_season_leaders_page(client):
    page = client.get("/rankings?league=preset:standard-ppr").get_data(as_text=True)
    assert "season leaders" in page
    pts = [float(x) for x in re.findall(r'<td class="num strong cell-good">([\d.]+)</td>', page)]
    assert len(pts) > 100 and pts == sorted(pts, reverse=True)
    assert re.search(r'class="pos-tag pos-RB">RB 1</span>', page)
