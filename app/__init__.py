"""Front Office web app (local only).

Run:  flask --app app run --debug --port 5050     then open http://127.0.0.1:5050
"""

from dataclasses import fields
from pathlib import Path

import polars as pl
from flask import Flask, abort, flash, redirect, render_template, request, url_for

from app.draft_routes import bp as draft_bp
from app.lines import upcoming_lines
from src.draft.engine import DRAFTS_DIR
from src.draft.session import BOARD_SEASON, board_for
from src.predict.season_stats import leaders, through_week
from src.predict.league_view import PREDICTIONS, best_lineup, latest_run, league_projections, run_label
from src.scoring.config import (
    LEAGUES_DIR, PLANNED_TYPES, PRESETS, SUPPORTED_TYPES, League, LeagueConfig, Roster, Scoring,
    list_leagues, load_league, save_league, slugify,
)

PARTS = (("league", League), ("roster", Roster), ("scoring", Scoring))


def form_sections(config: LeagueConfig, raw: dict | None = None) -> dict:
    """Group every numeric setting for the template. `raw` holds submitted text to redisplay on error.
    Planned settings are left out of the menu until they're supported."""
    raw = raw or {}

    def info(part_name, f):
        key = f"{part_name}.{f.name}"
        value = raw.get(key, getattr(getattr(config, part_name), f.name))
        return {"key": key, "value": value, **f.metadata}

    scoring_groups: dict[str, list] = {}
    for f in fields(Scoring):
        scoring_groups.setdefault(f.metadata["group"], []).append(info("scoring", f))
    return {
        "teams": info("league", next(f for f in fields(League) if f.name == "teams")),
        "roster": [info("roster", f) for f in fields(Roster) if not f.metadata["planned"]],
        "scoring": scoring_groups,
    }


def parse_form(form) -> tuple[LeagueConfig, list[str]]:
    """Build a config from submitted form fields. Unparseable numbers become errors and fall back
    to the default so the rest of the form can still be validated. Planned settings aren't in the
    menu, so they always keep their default."""
    errors, data = [], {"league": {}, "roster": {}, "scoring": {}}
    data["league"]["name"] = form.get("league.name", "").strip()
    data["league"]["type"] = form.get("league.type", "redraft")

    for part_name, part_cls in PARTS:
        for f in fields(part_cls):
            if "min" not in f.metadata or f.metadata["planned"]:
                continue
            text = form.get(f"{part_name}.{f.name}", "").strip()
            number = float if part_name == "scoring" else int
            try:
                data[part_name][f.name] = number(text)
            except ValueError:
                errors.append(f"{f.metadata['label']} must be a {'number' if number is float else 'whole number'}.")

    config = LeagueConfig.from_dict(data)
    return config, errors + config.validate()


def weekly_league(choice: str | None, args, leagues_dir: Path) -> tuple[LeagueConfig, str, list[str]]:
    """Which rules the weekly page scores with: a saved league, a preset, or custom settings typed
    into the settings bar (sent as the same field names as the league form). Default: the first saved
    league, else standard PPR."""
    if choice == "custom":
        # any field not sent keeps the standard-PPR default (lets a shared link set just a few rules)
        defaults = form_sections(LeagueConfig.from_dict(PRESETS["standard-ppr"].to_dict()))
        base = {i["key"]: str(i["value"]) for i in [defaults["teams"], *defaults["roster"],
                                                   *[x for g in defaults["scoring"].values() for x in g]]}
        sent = {k: v for k, v in args.to_dict().items() if v.strip()}
        config, errors = parse_form({**base, "league.name": "Custom", **sent})
        return config, "custom", errors
    if choice and choice.startswith("preset:") and choice[7:] in PRESETS:
        return LeagueConfig.from_dict(PRESETS[choice[7:]].to_dict()), choice, []
    saved = list_leagues(leagues_dir)
    if choice and (leagues_dir / f"{choice}.json").exists():
        return load_league(leagues_dir / f"{choice}.json"), choice, []
    if saved:
        slug, config = next(iter(saved.items()))
        return config, slug, []
    return LeagueConfig.from_dict(PRESETS["standard-ppr"].to_dict()), "preset:standard-ppr", []


def create_app(leagues_dir: Path = LEAGUES_DIR, lines_provider=upcoming_lines,
               predictions_dir: Path = PREDICTIONS, drafts_dir: Path = DRAFTS_DIR) -> Flask:
    app = Flask(__name__)
    app.secret_key = "local-dev-only"
    app.config.update(LEAGUES_DIR=leagues_dir, DRAFTS_DIR=drafts_dir)
    app.register_blueprint(draft_bp)

    @app.context_processor
    def scoreboard():
        try:
            return {"lines": lines_provider()}
        except Exception:  # the strip is decoration; never break a page over it
            return {"lines": []}

    def render_form(config, slug=None, errors=(), raw=None, status=200):
        return render_template(
            "league_form.html", config=config, slug=slug, errors=errors,
            sections=form_sections(config, raw), supported=SUPPORTED_TYPES, planned=PLANNED_TYPES,
            presets=PRESETS,
        ), status

    @app.get("/")
    def index():
        return render_template("index.html", leagues=list_leagues(leagues_dir), presets=PRESETS)

    @app.get("/weekly")
    def weekly():
        config, choice, errors = weekly_league(request.args.get("league"), request.args, leagues_dir)
        run = latest_run(predictions_dir)
        rows = league_projections(run, config.scoring).to_dicts() if run else []
        return render_template(
            "weekly.html", config=config, choice=choice, errors=errors, rows=rows,
            run=run_label(run) if run else None, leagues=list_leagues(leagues_dir), presets=PRESETS,
            sections=form_sections(config), superflex=config.roster.SUPERFLEX > 0)

    @app.get("/rankings")
    def rankings():
        config, choice, errors = weekly_league(request.args.get("league"), request.args, leagues_dir)
        view = "projections" if request.args.get("view") == "projections" else "leaders"
        common = dict(config=config, choice=choice, errors=errors, view=view, leagues=list_leagues(leagues_dir),
                      presets=PRESETS, season=BOARD_SEASON, superflex=config.roster.SUPERFLEX > 0)
        board, _ = board_for(config)
        if view == "projections":
            rows = (board.sort("points", descending=True)
                    .with_columns(pos_rank=pl.col("points").rank("ordinal", descending=True).over("position").cast(pl.Int64),
                                  adp_pos=pl.col("adp").rank("ordinal").over("position").cast(pl.Int64))
                    .to_dicts())
            return render_template("rankings_projections.html", rows=rows, **common)
        run = latest_run(predictions_dir, need="season_stats.csv")
        if run is None:
            return render_template("rankings_leaders.html", rows=[], week=None, **common)
        # our preseason call for each player, to grade it: his position rank by projected points
        pre = dict(board.with_columns(r=pl.col("points").rank("ordinal", descending=True).over("position").cast(pl.Int64))
                   .select("player_id", "r").rows())
        rows = leaders(run / "season_stats.csv", config.scoring).with_columns(
            pre_rank=pl.col("player_id").replace_strict(pre, default=None, return_dtype=pl.Int64)).to_dicts()
        return render_template("rankings_leaders.html", rows=rows, week=through_week(run / "season_stats.csv"), **common)

    @app.get("/lineup")
    def lineup():
        config, choice, errors = weekly_league(request.args.get("league"), request.args, leagues_dir)
        run = latest_run(predictions_dir)
        rows = league_projections(run, config.scoring).to_dicts() if run else []
        chosen = list(dict.fromkeys(request.args.getlist("p")))
        by_id = {r["player_id"]: r for r in rows}
        mine = [by_id[i] for i in chosen if i in by_id]
        result = best_lineup(mine, config.roster) if mine else None
        return render_template(
            "lineup.html", config=config, choice=choice, errors=errors, run=run_label(run) if run else None,
            leagues=list_leagues(leagues_dir), presets=PRESETS, players=rows, chosen=[r["player_id"] for r in mine],
            result=result, missing=[i for i in chosen if i not in by_id])

    @app.get("/leagues/new")
    def new_league():
        preset = PRESETS.get(request.args.get("preset", "standard-ppr"), PRESETS["standard-ppr"])
        config = LeagueConfig.from_dict(preset.to_dict())
        config.league.name = "My League"
        return render_form(config)

    @app.get("/leagues/<slug>")
    def edit_league(slug):
        path = leagues_dir / f"{slug}.json"
        if not path.exists():
            abort(404)
        return render_form(load_league(path), slug=slug)

    @app.post("/leagues/save")
    def save():
        original = request.form.get("original_slug") or None
        config, errors = parse_form(request.form)
        if errors:
            return render_form(config, slug=original, errors=errors, raw=request.form, status=400)

        new_slug = slugify(config.league.name)
        if new_slug != original and (leagues_dir / f"{new_slug}.json").exists():
            return render_form(config, slug=original, raw=request.form, status=400,
                               errors=[f"A league named '{config.league.name}' already exists."])
        save_league(config, leagues_dir)
        if original and original != new_slug:
            (leagues_dir / f"{original}.json").unlink(missing_ok=True)
        flash(f"Saved {config.league.name} ({config.summary()}).")
        return redirect(url_for("index"))

    @app.post("/leagues/<slug>/delete")
    def delete(slug):
        path = leagues_dir / f"{slug}.json"
        if path.exists():
            name = load_league(path).league.name
            path.unlink()
            flash(f"Deleted {name}.")
        return redirect(url_for("index"))

    return app
