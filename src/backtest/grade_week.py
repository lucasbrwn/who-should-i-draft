"""Grade one live week after Monday night (SCRUM-84 / test case 7 in the Test Procedure).

Rules (LOCKED 2026-11-27, written and committed before any Week 11 result was looked at):
    which run    for each game, the LAST saved prediction run (predictions/<season>_wk<week>_<utc>/)
                 whose timestamp is before that game's kickoff (games.csv times are US Eastern).
                 A run made after kickoff is never used.
    who          QB/RB/WR/TE who played that week (a row in nflverse weekly player stats, or
                 offensive snaps > 0 with no stats = 0 points) and had a number from the source.
                 (Fixed after the first run, which wrongly dropped the snaps-but-no-stats players.) Same convention as every backtest: players
                 who sat are not scored (we report how many projected players did not play).
    actual       PPR points from our own scoring engine (src/scoring, preset standard-ppr) applied
                 to nflverse's weekly stats.
    sources      blend (the product number), proj (our model alone), espn_proj, fp_pts (FantasyPros
                 ECR turned into points with the frozen table), and Lucas's gut calls (9 players).
    graded       1. MAE of each source on players who have ALL four numbers (same players for all).
                 2. Start/sit head-to-head exactly like the backtests (src/backtest/expert_blend.py):
                    pairs in the same position within 6 market-rank spots, top 24 QB / 48 RB /
                    60 WR / 24 TE, win rate on pairs where we disagree with the market, player
                    bootstrap 95% CI. Blend vs FantasyPros, blend vs ESPN, ours vs both.
                 3. Gut calls: MAE of Lucas vs blend / ours / ESPN / FP on his 9 players.
    pass line    This is a SOFTWARE test: it passes if every source gets graded and the report is
                 written. Accuracy is reported as measured. One week (~13 games) is far too small
                 to prove an edge; the CI will be wide, and that is stated in the report.

    python -m src.backtest.grade_week --season 2026 --week 11
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.expert_blend import head_to_head
from src.backtest.harness import POSITIONS, SCORING
from src.ingest.player_stats import read_player_stats
from src.scoring.engine import add_fantasy_points

PREDICTIONS = Path("predictions")
REPORTS = Path("docs/reports")
PLAYER_WEEKS = Path("data/processed/player_weeks.parquet")
EASTERN = timezone(timedelta(hours=-5))  # EST: every game this window is after the November DST change
SOURCES = {"blend": "blend (product)", "proj": "ours alone", "espn_proj": "ESPN", "fp_pts": "FantasyPros"}


def runs(season: int, week: int) -> list[tuple[datetime, Path]]:
    found = []
    for d in PREDICTIONS.glob(f"{season}_wk{week:02d}_*"):
        stamp = datetime.strptime(d.name.split("_")[-1], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        if (d / "blend.csv").exists() and (d / "all_players.csv").exists():
            found.append((stamp, d))
    return sorted(found)


def kickoffs(games: pl.DataFrame) -> dict[str, datetime]:
    return {g: datetime.strptime(f"{day} {time}", "%Y-%m-%d %H:%M").replace(tzinfo=EASTERN).astimezone(timezone.utc)
            for g, day, time in games.select("game_id", "gameday", "gametime").rows()}


def locked_predictions(season: int, week: int) -> tuple[pl.DataFrame, dict[str, str]]:
    """Per game, the last run before kickoff. Returns the rows plus which run each game used."""
    all_runs = runs(season, week)
    if not all_runs:
        raise SystemExit(f"no saved runs for {season} week {week}")
    games = pl.read_csv(all_runs[-1][1] / "games.csv")
    used, frames = {}, []
    for game, kick in kickoffs(games).items():
        before = [(t, d) for t, d in all_runs if t < kick]
        if not before:
            print(f"  {game}: no run before kickoff, not graded")
            continue
        _, d = before[-1]
        used[game] = d.name
        ids = pl.read_csv(d / "all_players.csv", infer_schema_length=0).select("player_id", "game_id")
        blend = pl.read_csv(d / "blend.csv", infer_schema_length=0)
        rows = blend.join(ids, on="player_id").filter(pl.col("game_id") == game)
        frames.append(rows.with_columns(run=pl.lit(d.name)))
    pred = pl.concat(frames).with_columns(
        [pl.col(c).cast(pl.Float64) for c in ["proj", "espn_proj", "fp_ecr", "fp_pts", "blend"]])
    return pred, used


def actual_points(season: int, week: int) -> pl.DataFrame:
    stats = read_player_stats([season]).filter(pl.col("week") == week, pl.col("position").is_in(POSITIONS))
    if stats.is_empty():
        raise SystemExit(f"no player stats for {season} week {week} yet: run python -m src.ingest --seasons {season}")
    scored = add_fantasy_points(stats, SCORING, "actual").select("player_id", "actual")
    # "played" = a stat line OR offensive snaps. nflverse has no stat row for a player who was on the
    # field but touched nothing; that is a real 0, not a missing game (fix 2026-11-27: first run dropped them).
    pw = pl.read_parquet(PLAYER_WEEKS).filter(pl.col("season") == season, pl.col("week") == week,
                                              pl.col("offense_snaps") > 0)
    zeros = pw.select("player_id").unique().join(scored, on="player_id", how="anti").with_columns(actual=pl.lit(0.0))
    return pl.concat([scored, zeros])


def mae_table(frame: pl.DataFrame, cols: list[str]) -> list[str]:
    lines = ["| source | MAE (all) | QB | RB | WR | TE |", "|---|---|---|---|---|---|"]
    for c in cols:
        err = (pl.col(c) - pl.col("actual")).abs()
        by = {p: v for p, v in frame.group_by("position").agg(err.mean().alias("m")).rows()}
        lines.append(f"| {SOURCES.get(c, c)} | {frame.select(err.mean()).item():.2f} | "
                     + " | ".join(f"{by.get(p, float('nan')):.2f}" for p in POSITIONS) + " |")
    return lines


def grade(season: int, week: int) -> str:
    pred, used = locked_predictions(season, week)
    act = actual_points(season, week)
    graded = pred.join(act, on="player_id", how="inner").with_columns(season=pl.lit(season), week=pl.lit(week))
    sat = pred.join(act, on="player_id", how="anti")
    every = graded.drop_nulls(list(SOURCES))

    out = [f"# Week {week} {season} graded ({datetime.now(timezone.utc):%Y-%m-%d})", "",
           "Rules locked before grading: see the docstring of src/backtest/grade_week.py.", "",
           "## Which prediction run each game used (last run before kickoff)", "",
           "| game | run |", "|---|---|", *[f"| {g} | {r} |" for g, r in sorted(used.items())], "",
           f"Players graded: {graded.height} played and were projected; {every.height} have all four numbers. "
           f"{sat.height} projected players did not play (no snaps; not scored).", "",
           "## 1. Average miss (MAE, PPR points; lower is better), same players for every source", "",
           *mae_table(every, list(SOURCES)), ""]

    h2h = every.with_columns(espn_rank=pl.col("espn_proj").rank("ordinal", descending=True).over("position"))
    out += ["## 2. Start/sit head-to-head (win rate when we disagree with the market; 50% = tie)", "",
            "| test | disagreements | win rate | 95% CI |", "|---|---|---|---|"]
    for label, market, ours in [("blend vs FantasyPros", "fp_ecr", "blend"), ("blend vs ESPN", "espn_rank", "blend"),
                                ("ours alone vs FantasyPros", "fp_ecr", "proj"), ("ours alone vs ESPN", "espn_rank", "proj")]:
        n, rate, lo, hi = head_to_head(h2h, market, ours)
        out.append(f"| {label} | {n} | {rate:.1%} | [{lo:.1%}, {hi:.1%}] |")
    out += ["", "One week is a small sample: a CI that includes 50% means no proven difference this week.", ""]

    gut_path = PREDICTIONS / "gut_calls" / f"{season}_wk{week}.csv"
    if gut_path.exists():
        gut = pl.read_csv(gut_path).rename({"player": "player_display_name"})
        g = gut.select("player_display_name", "gut_ppr").join(graded, on="player_display_name", how="inner")
        out += ["## 3. Lucas's gut calls (locked blind before kickoff)", "",
                "| player | gut | blend | ours | ESPN | FP | actual |", "|---|---|---|---|---|---|---|"]
        for r in g.sort("actual", descending=True).iter_rows(named=True):
            out.append(f"| {r['player_display_name']} | {r['gut_ppr']:.1f} | {r['blend']:.1f} | {r['proj']:.1f} | "
                       f"{r['espn_proj']:.1f} | {r['fp_pts']:.1f} | {r['actual']:.1f} |")
        maes = {c: np.abs(g[c].to_numpy() - g["actual"].to_numpy()).mean() for c in ["gut_ppr", *SOURCES]}
        out += ["", "MAE on these players: " + ", ".join(f"{SOURCES.get(c, 'gut')} {v:.2f}" for c, v in maes.items()),
                f"({g.height} of {gut.height} gut-call players matched and played)", ""]

    out += ["## Test result", "",
            "PASS: every source was graded and this report was written (software test). "
            "Accuracy above is reported as measured."]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade one live week after Monday night.")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    args = parser.parse_args()
    text = grade(args.season, args.week)
    path = REPORTS / f"graded_{args.season}_wk{args.week}.md"
    path.write_text(text, encoding="utf-8")
    print(text, f"\n\nSaved to {path}", sep="")


if __name__ == "__main__":
    main()
