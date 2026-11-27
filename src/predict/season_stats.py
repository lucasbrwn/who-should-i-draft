"""Season-to-date games for the Rankings page ("season leaders").

    games(season, before_week)   one row per QB/RB/WR/TE game played this season before `before_week`:
                                 the stat columns the scoring engine reads, offensive snap share, team,
                                 headshot link. Saved by python -m src.predict as season_stats.csv in each
                                 run folder, so the website (and a fresh clone) has it without raw data.
    leaders(path, scoring)       those games scored with a league's rules, totalled per player, best first.

"Played" = a stat line or an offensive snap (the player-week table's rule): a game on the field with no
touches counts as played, with 0 points.
"""

from pathlib import Path

import polars as pl

from src.ingest.player_stats import read_player_stats
from src.scoring.config import Scoring
from src.scoring.engine import PER_UNIT, add_fantasy_points

PW_PATH = Path("data/processed/player_weeks.parquet")
POSITIONS = ["QB", "RB", "WR", "TE"]
STAT_COLS = [*PER_UNIT, "fumbles_lost_total", "fumbles_total"]


def games(season: int, before_week: int) -> pl.DataFrame:
    pw = (pl.read_parquet(PW_PATH, columns=["player_id", "player_display_name", "position", "season", "week", "team",
                                            "offense_pct"])
          .filter(pl.col("season") == season, pl.col("week") < before_week, pl.col("position").is_in(POSITIONS)))
    raw = read_player_stats([season]).filter(pl.col("week") < before_week)
    stats = raw.select("player_id", "week", "headshot_url", *[pl.col(c).cast(pl.Float64) for c in STAT_COLS if c in raw.columns])
    return (pw.join(stats, on=["player_id", "week"], how="left")
            .with_columns([pl.col(c).fill_null(0.0) for c in STAT_COLS if c in stats.columns])
            .drop("season").sort("player_id", "week"))


def leaders(path: Path, scoring: Scoring) -> pl.DataFrame:
    g = pl.read_csv(path, schema_overrides={"player_id": pl.String}, infer_schema_length=10000)
    g = add_fantasy_points(g, scoring, "pts")
    per = (g.sort("week").group_by("player_id").agg(
               name=pl.col("player_display_name").last(), position=pl.col("position").last(),
               team=pl.col("team").last(), headshot=pl.col("headshot_url").drop_nulls().last(),
               points=pl.col("pts").sum(), games=pl.len(), best=pl.col("pts").max(),
               snap_pct=pl.col("offense_pct").mean())
           .with_columns(ppg=pl.col("points") / pl.col("games"))
           .sort(["points", "ppg"], descending=True))
    return per.with_columns(
        overall=pl.int_range(1, pl.len() + 1),
        pos_rank=pl.col("points").rank("ordinal", descending=True).over("position").cast(pl.Int64),
        ppg_pos_rank=pl.col("ppg").rank("ordinal", descending=True).over("position").cast(pl.Int64))


def through_week(path: Path) -> int | None:
    weeks = pl.read_csv(path, columns=["week"])["week"]
    return int(weeks.max()) if weeks.len() else None
