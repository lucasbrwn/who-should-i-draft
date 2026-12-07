"""NFL Next Gen Stats season totals (player tracking data, nflverse load_nextgen_stats), 2016+.

Why (2026-11-29 grading): the draft board mostly sees VOLUME (carries, yards, touches), so it can't tell a
talented back on a bad team from an average back on a good one. Next Gen Stats measures the player
separately from his situation:
    rushing    rush yards over expected (yards beyond what an average back gets with the same blockers and
               defenders), share of carries against 8+ defenders in the box, time to the line of scrimmage
    receiving  separation from the nearest defender, cushion, yards after catch over expected
    passing    completion % over expected, time to throw, aggressiveness (throws into tight coverage)

NGS only lists players with enough attempts (e.g. a qualifying number of carries), so part-time players
are blank, which the season model handles as missing. Week 0 rows are the regular-season totals.

Usage:
    python -m src.ingest.nextgen
    python -m src.ingest.nextgen --seasons 2026
"""

import argparse
from pathlib import Path

import nflreadpy
import polars as pl

from src.ingest.player_stats import default_seasons

RAW_DIR = Path("data/raw/nextgen")
FIRST_SEASON = 2016  # Next Gen Stats starts in 2016
STAT_TYPES = ["rushing", "receiving", "passing"]

# NGS column -> our input name (each becomes "<name>_prev" on the next season's draft board)
COLUMNS = {
    "rushing": {"rush_yards_over_expected_per_att": "ngs_ryoe_per_att", "rush_yards_over_expected": "ngs_ryoe",
                "rush_pct_over_expected": "ngs_rush_pct_over_exp",
                "percent_attempts_gte_eight_defenders": "ngs_eight_box_pct", "avg_time_to_los": "ngs_time_to_los",
                "efficiency": "ngs_rush_efficiency"},
    "receiving": {"avg_separation": "ngs_separation", "avg_cushion": "ngs_cushion",
                  "avg_yac_above_expectation": "ngs_yac_over_exp", "avg_intended_air_yards": "ngs_intended_air_yards",
                  "catch_percentage": "ngs_catch_pct"},
    "passing": {"completion_percentage_above_expectation": "ngs_cpoe", "avg_time_to_throw": "ngs_time_to_throw",
                "aggressiveness": "ngs_aggressiveness", "avg_air_yards_to_sticks": "ngs_air_yards_to_sticks"},
}
INPUTS = [f"{name}_prev" for cols in COLUMNS.values() for name in cols.values()]


def season_path(stat_type: str, season: int) -> Path:
    return RAW_DIR / f"{stat_type}_{season}.parquet"


def season_totals(raw: pl.DataFrame, stat_type: str) -> pl.DataFrame:
    """One row per player-season: the regular-season totals (week 0), renamed to our input names."""
    cols = COLUMNS[stat_type]
    return (raw.filter(pl.col("season_type") == "REG", pl.col("week") == 0, pl.col("player_gsis_id").is_not_null())
            .select(pl.col("player_gsis_id").alias("player_id"), pl.col("season").cast(pl.Int32),
                    *[pl.col(src).cast(pl.Float64).alias(dst) for src, dst in cols.items()])
            .unique(["player_id", "season"], keep="first", maintain_order=True))


def check_nextgen(raw: pl.DataFrame, stat_type: str) -> list[str]:
    issues = []
    totals = raw.filter(pl.col("season_type") == "REG", pl.col("week") == 0)
    if totals.is_empty():
        issues.append("no regular-season totals (week 0) rows")
    missing_id = totals.filter(pl.col("player_gsis_id").is_null()).height
    if missing_id:
        issues.append(f"{missing_id} season-total rows without a player ID")
    dupes = totals.height - totals.unique(["player_gsis_id", "season"]).height
    if dupes:
        issues.append(f"{dupes} players with more than one season-total row (first one kept)")
    absent = [c for c in COLUMNS[stat_type] if c not in raw.columns]
    if absent:
        issues.append(f"missing columns: {absent}")
    return issues


def ingest(seasons: list[int]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in [s for s in seasons if s >= FIRST_SEASON]:
        for stat_type in STAT_TYPES:
            try:
                raw = nflreadpy.load_nextgen_stats([season], stat_type=stat_type)
            except Exception as exc:  # the current season can lag behind
                print(f"{season} {stat_type}: not available ({exc.__class__.__name__})")
                continue
            raw.write_parquet(season_path(stat_type, season))
            n = season_totals(raw, stat_type).height
            print(f"{season} {stat_type}: {raw.height:,} rows, {n} players with season totals -> {season_path(stat_type, season)}")
            for issue in check_nextgen(raw, stat_type):
                print(f"  ! {issue}")


def prev_season_inputs(seasons: list[int]) -> pl.DataFrame:
    """player_id, season, and every INPUTS column: the player's Next Gen Stats from the season BEFORE `season`
    (what is known on draft day). Players NGS didn't list get no row (blank inputs after the join)."""
    frames = []
    for stat_type in STAT_TYPES:
        per_type = [season_totals(pl.read_parquet(season_path(stat_type, s - 1)), stat_type)
                    for s in seasons if season_path(stat_type, s - 1).exists()]
        if per_type:
            frames.append(pl.concat(per_type))
    schema = {"player_id": pl.String, "season": pl.Int32, **{c: pl.Float64 for c in INPUTS}}
    if not frames:
        return pl.DataFrame(schema=schema)
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, on=["player_id", "season"], how="full", coalesce=True)
    out = (out.with_columns(pl.col("season") + 1)
           .rename({c: f"{c}_prev" for c in out.columns if c.startswith("ngs_")}))
    return out.select([pl.col(c) if c in out.columns else pl.lit(None, dtype=t).alias(c) for c, t in schema.items()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=None)
    args = parser.parse_args()
    ingest(args.seasons or default_seasons())


if __name__ == "__main__":
    main()
