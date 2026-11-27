"""The weekly number for ANY league (weekly page in the web app).

The blend (src/models/expert_blend.py) is PPR, because ESPN and FantasyPros only publish PPR.
For another league we keep the blend and add the scoring difference our own model sees:

    league points = blend + (our stats scored with YOUR rules - our stats scored as PPR) x chance he plays

Our stats = the model's per-stat projection IF he plays (stats.csv, saved by python -m src.predict).
So half-PPR subtracts 0.5 x projected catches, 0.1 per passing yard adds 0.06 x projected passing yards,
TE premium adds per TE catch, etc. In a PPR league the adjustment is exactly 0 and this IS the blend.
Approximation (labelled in the app): bonuses (300+ yds) are scored on the projected average, not on
the chance of reaching them. The likely range moves by the same amount.
"""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from src.backtest.harness import SCORING as PPR
from src.predict.week import STAT_PREFIX
from src.scoring.config import SLOT_ELIGIBILITY, Scoring
from src.scoring.engine import add_fantasy_points
from src.scoring.lineup import FILL_ORDER, Player, optimal_lineup

PREDICTIONS = Path("predictions")
EASTERN = ZoneInfo("America/New_York")  # nflverse game times are US Eastern


def kickoffs(run: Path) -> pl.DataFrame:
    """game_id -> kickoff (UTC) and a readable label like 'SUN 1:00 PM'."""
    games = pl.read_csv(run / "games.csv")
    rows = []
    for game, day, time in games.select("game_id", "gameday", "gametime").rows():
        local = datetime.strptime(f"{day} {time or '13:00'}", "%Y-%m-%d %H:%M").replace(tzinfo=EASTERN)
        rows.append((game, local.astimezone(timezone.utc),
                     f"{local:%a}".upper() + " " + f"{local:%I:%M %p}".lstrip("0")))
    return pl.DataFrame(rows, schema=["game_id", "kickoff", "kickoff_label"], orient="row")


def latest_run(root: Path = PREDICTIONS, need: str | None = None) -> Path | None:
    """Newest saved run that has everything the page needs (blend + per-stat projections, or the file `need`)."""
    files = (need,) if need else ("blend.csv", "all_players.csv", "stats.csv")
    runs = [d for d in root.glob("*_wk*_*") if all((d / f).exists() for f in files)]
    return max(runs, key=lambda d: d.name.split("_")[-1], default=None)


def run_label(run: Path) -> dict:
    season, week, stamp = run.name.split("_")
    return {"season": int(season), "week": int(week.removeprefix("wk")), "stamp": stamp}


def _score(stats: pl.DataFrame, scoring: Scoring) -> pl.Series:
    return add_fantasy_points(stats, scoring, "pts")["pts"]


def league_projections(run: Path, scoring: Scoring, now: datetime | None = None) -> pl.DataFrame:
    """One row per player, best first: the blend moved to this league's scoring.
    started = his game has kicked off (the projection is locked history, not advice)."""
    now = now or datetime.now(timezone.utc)
    ids = {"player_id": pl.String}
    players = pl.read_csv(run / "all_players.csv", schema_overrides=ids)
    blend = pl.read_csv(run / "blend.csv", schema_overrides=ids).select("player_id", "blend", "blend_sources",
                                                                        "espn_proj", "fp_pts")
    stats = pl.read_csv(run / "stats.csv", schema_overrides=ids)
    stats = stats.join(players.select("player_id", "position"), on="player_id")
    raw = stats.select("position", *[pl.col(c).alias(c.removeprefix(STAT_PREFIX))
                                     for c in stats.columns if c.startswith(STAT_PREFIX)]).fill_null(0)
    diff = stats.select("player_id").with_columns(if_plays_diff=_score(raw, scoring) - _score(raw, PPR))

    out = (players.join(blend, on="player_id", how="left").join(diff, on="player_id", how="left")
           .join(kickoffs(run), on="game_id", how="left")
           .with_columns(adj=(pl.col("if_plays_diff").fill_null(0) * pl.col("p_play").fill_null(0)),
                         started=pl.col("kickoff").is_not_null() & (pl.col("kickoff") <= now)))
    # a player with no blend (no expert numbers) falls back to our own projection, flagged by blend_sources
    base = pl.coalesce("blend", "proj")
    return (out.with_columns(
                points=(base + pl.col("adj")).round(1),
                low=(pl.col("likely_low") + pl.col("adj")).clip(0).round(1),
                high=(pl.col("likely_high") + pl.col("adj")).round(1),
                blend_sources=pl.col("blend_sources").fill_null(1),
                out=pl.col("p_play").fill_null(0) == 0)
            .sort(["out", "points"], descending=[False, True], nulls_last=True)
            .select("player_id", "player_display_name", "position", "team", "opponent_team", "report_status",
                    "p_play", "points", "low", "high", "blend_sources", "out", "kickoff_label", "started"))


CLOSE_CALL = 1.5  # points: a bench player this close to a starter he could replace is flagged


def best_lineup(rows: list[dict], roster) -> dict:
    """Start/sit for one team. rows = league_projections rows for the user's players.
    Returns starters [{slot, row}], bench [{row, close}], and empty starting slots. Uses the same
    optimal-lineup code as scoring and the draft (src/scoring/lineup.py). Ruled-out players never start.
    K / DST aren't projected: the page tells the user to set those themselves."""
    by_id = {r["player_id"]: r for r in rows}
    healthy = [Player(r["player_id"], r["position"], r["points"] or 0.0) for r in rows if not r["out"]]
    skill_roster = replace_kdst(roster)
    lineup = optimal_lineup(healthy, skill_roster)
    starters, used = [], set()
    for slot in FILL_ORDER:
        for k in range(getattr(skill_roster, slot)):
            players = lineup.get(slot, [])
            if k < len(players):
                used.add(players[k].id)
                starters.append({"slot": slot, "row": by_id[players[k].id]})
            else:
                starters.append({"slot": slot, "row": None})
    bench = []
    for r in sorted((r for r in rows if r["player_id"] not in used), key=lambda r: (r["out"], -(r["points"] or 0))):
        close = None
        if not r["out"] and not r["started"]:  # a player whose game kicked off is locked: no swap to suggest
            rivals = [s["row"] for s in starters if s["row"] and not s["row"]["started"]
                      and r["position"] in SLOT_ELIGIBILITY[s["slot"]]]
            if rivals:
                weakest = min(rivals, key=lambda x: x["points"] or 0)
                gap = (weakest["points"] or 0) - (r["points"] or 0)
                if gap <= CLOSE_CALL:
                    close = {"name": weakest["player_display_name"], "gap": round(gap, 1)}
        bench.append({"row": r, "close": close})
    for s in starters:  # mark starters who are in a close call too
        if s["row"]:
            s["close"] = next((b["row"]["player_display_name"] for b in bench
                               if b["close"] and b["close"]["name"] == s["row"]["player_display_name"]), None)
    total = sum(s["row"]["points"] or 0 for s in starters if s["row"])
    return {"starters": starters, "bench": bench, "total": round(total, 1),
            "kdst": [k for k in ("K", "DST") for _ in range(getattr(roster, k))]}


def replace_kdst(roster):
    """The roster's starting slots without K / DST (not projected)."""
    return replace(roster, K=0, DST=0)
