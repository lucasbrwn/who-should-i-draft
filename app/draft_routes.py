"""Draft room pages (SCRUM-62 board, 63 on-the-clock, 64 my team, 65 mock draft in the browser).

    GET  /draft                          start a draft / resume a saved one
    POST /draft/new                      create (league, your slot, 3rd-round reversal, mock mode)
    GET  /draft/<league>/<id>            the draft room
    POST /draft/<league>/<id>/pick       record a pick for whoever is on the clock (then mock teams pick)
    POST /draft/<league>/<id>/undo       undo (mock: back to before your last pick)
    GET  /draft/<league>/<id>/recommend  JSON: the simulation recommender's top 3 with reasons (~7-10 s)

A draft's league is a saved league slug or "preset-<key>". Drafts save to data/drafts/<league>/<id>.json.
"""

from pathlib import Path

from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, url_for

from src.draft.engine import KDST, Draft, list_drafts, load_draft
from src.draft.recommender import recommend
from src.draft.session import BOARD_SEASON, advance, board_for, explain, my_lineup, undo_my_last, user_team
from src.scoring.config import PRESETS, LeagueConfig, list_leagues, load_league

bp = Blueprint("draft", __name__)
PRESET_PREFIX = "preset-"


def _dirs() -> tuple[Path, Path]:
    return current_app.config["LEAGUES_DIR"], current_app.config["DRAFTS_DIR"]


def league_config(slug: str) -> LeagueConfig:
    leagues_dir, _ = _dirs()
    if slug.startswith(PRESET_PREFIX) and slug[len(PRESET_PREFIX):] in PRESETS:
        return LeagueConfig.from_dict(PRESETS[slug[len(PRESET_PREFIX):]].to_dict())
    path = leagues_dir / f"{slug}.json"
    if not path.exists():
        abort(404)
    return load_league(path)


def league_name(slug: str) -> str:
    return league_config(slug).league.name


def open_draft(slug: str, draft_id: str) -> tuple[Draft, LeagueConfig]:
    _, drafts_dir = _dirs()
    path = drafts_dir / slug / f"{draft_id}.json"
    if not path.exists():
        abort(404)
    return load_draft(path), league_config(slug)


def all_league_slugs() -> list[tuple[str, str]]:
    leagues_dir, _ = _dirs()
    saved = [(slug, c.league.name) for slug, c in list_leagues(leagues_dir).items()]
    return saved + [(PRESET_PREFIX + k, p.league.name) for k, p in PRESETS.items()]


@bp.get("/draft")
def home():
    _, drafts_dir = _dirs()
    saved = []
    for slug, name in all_league_slugs():
        for path in reversed(list_drafts(slug, drafts_dir)):
            d = load_draft(path)
            saved.append({"slug": slug, "league": name, "draft": d,
                          "status": "Complete" if d.is_complete else f"Pick {d.next_overall} of {d.total_picks}"})
    return render_template("draft_home.html", leagues=all_league_slugs(), saved=saved,
                           teams={slug: league_config(slug).league.teams for slug, _ in all_league_slugs()})


@bp.post("/draft/new")
def new():
    slug = request.form.get("league", "")
    config = league_config(slug)
    try:
        slot = int(request.form.get("slot", "1"))
        draft = Draft.for_league(slug, config, slot, third_round_reversal=bool(request.form.get("third_round_reversal")),
                                 mock=bool(request.form.get("mock")))
    except ValueError:
        flash(f"Draft slot must be a number from 1 to {config.league.teams}.")
        return redirect(url_for("draft.home"))
    _, pool = board_for(config)
    advance(draft, pool, config)
    draft.save(_dirs()[1])
    return redirect(url_for("draft.room", slug=slug, draft_id=draft.draft_id))


@bp.get("/draft/<slug>/<draft_id>")
def room(slug, draft_id):
    draft, config = open_draft(slug, draft_id)
    board, _ = board_for(config)
    taken = draft.taken()
    points = dict(board.select("player_id", "points").rows())
    available = board.filter(~board["player_id"].is_in(list(taken))).sort("vor", descending=True).to_dicts()
    me = user_team(draft)
    lineup = my_lineup(draft, config, points)
    starters = sum(r["points"] or 0 for r in lineup if r["slot"] != "BN")
    on_clock = draft.on_clock
    return render_template(
        "draft_room.html", slug=slug, league=config.league.name, config=config, draft=draft, available=available,
        lineup=lineup, starters=round(starters), recent=list(reversed(draft.picks))[:12],
        on_clock=on_clock, my_turn=on_clock == me, me=me, season=BOARD_SEASON,
        need_kdst=draft.must_fill_kdst(on_clock, config) if on_clock is not None else [],
        round=draft.round_of(draft.next_overall) if on_clock is not None else None,
        pick_in_round=(draft.next_overall - 1) % draft.teams + 1 if on_clock is not None else None,
        next_mine=draft.next_pick_for(me, after=draft.next_overall - 1),
        superflex=config.roster.SUPERFLEX > 0)


@bp.post("/draft/<slug>/<draft_id>/pick")
def pick(slug, draft_id):
    draft, config = open_draft(slug, draft_id)
    board, pool = board_for(config)
    try:
        pos = request.form.get("kdst")
        if pos in KDST:
            name = request.form.get("name", "").strip() or f"{draft.team_names[draft.on_clock]} {pos}"
            draft.make_pick(f"{pos}-{name}-{draft.next_overall}", name, pos)
        else:
            pid = request.form.get("player_id", "")
            row = board.filter(board["player_id"] == pid)
            if row.is_empty():
                raise ValueError("That player isn't on the board.")
            draft.make_pick(pid, row["player_display_name"][0], row["position"][0])
    except ValueError as e:
        flash(str(e))
        return redirect(url_for("draft.room", slug=slug, draft_id=draft_id))
    advance(draft, pool, config)
    draft.save(_dirs()[1])
    return redirect(url_for("draft.room", slug=slug, draft_id=draft_id))


@bp.post("/draft/<slug>/<draft_id>/undo")
def undo(slug, draft_id):
    draft, config = open_draft(slug, draft_id)
    removed = undo_my_last(draft)
    if removed:
        flash(f"Undid {len(removed)} pick{'s' if len(removed) > 1 else ''}.")
    draft.save(_dirs()[1])
    return redirect(url_for("draft.room", slug=slug, draft_id=draft_id))


@bp.get("/draft/<slug>/<draft_id>/recommend")
def recommend_json(slug, draft_id):
    draft, config = open_draft(slug, draft_id)
    if draft.is_complete:
        return jsonify({"recs": []})
    board, pool = board_for(config)
    recs = explain(recommend(draft, pool, config)[:3], draft, board)
    return jsonify({"overall": draft.next_overall,
                    "recs": [{k: r.get(k) for k in ("player_id", "name", "position", "points", "reasons")} for r in recs]})
