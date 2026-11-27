"""Blended, opponent-adjusted defense rating by position (SCRUM-89, 2026-11-27).

Lucas: "defense really does matter." The existing opponent features (src/features/defense.py, matchup.py)
are raw windows (last 5 / season to date / last season) of fantasy points above expected allowed. They score
near zero in importance. Two things they don't do:
    1. Opponent adjustment: a defense that faced three weak offenses looks better than it is.
    2. Early-season blending: two games of this season are mostly noise; last season is a better start,
       but rosters change, so it should fade as this season's games come in.

Rating, for each defense and position, before each game (only earlier games are used):
    fpoe        fantasy points above expected the defense allowed to that position in a game
                (actual - expected PPR, expected from ff_opportunity; same as defense.py)
    offense     what that offense usually produces at the position: its earlier games this season,
                shrunk toward half of its last-season average with a prior worth K games
    resid       fpoe - offense                    (positive = the defense gave up more than usual)
    rating      the defense's earlier residuals this season, shrunk toward half of its last-season
                average residual with a prior worth K games
    K = 4 games, last season counts at REGRESS = 0.5 (fixed in advance, not tuned).

Feature on each player row: opp_def_rating = this week's opponent's rating against the player's position
(positive = a defense that gives up more than expected to that position).

    python -m src.features.defense_rating
"""

from pathlib import Path

import polars as pl

from src.features.defense import defense_games, fantasy_over_expected_allowed
from src.features.team import read_schedules

PLAYER_WEEKS_PATH = Path("data/processed/player_weeks.parquet")
OUT_PATH = Path("data/processed/features_defense_rating.parquet")
POSITIONS = ["QB", "RB", "WR", "TE"]
FEATURES = ["opp_def_rating"]
K = 4.0
REGRESS = 0.5


def long_games(pw: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    """One row per played defense-game-position: game_id, season, week, defteam, offense, position, fpoe."""
    allowed = fantasy_over_expected_allowed(pw)
    games = defense_games(schedules).join(allowed, on=["game_id", "defteam"], how="inner")
    return games.unpivot(index=["game_id", "season", "week", "defteam", "offense"],
                         on=[f"fpoe_{p.lower()}" for p in POSITIONS], variable_name="position", value_name="fpoe") \
        .with_columns(position=pl.col("position").str.replace("fpoe_", "").str.to_uppercase(),
                      fpoe=pl.col("fpoe").fill_null(0.0))


def shrunk_before(df: pl.DataFrame, team: str, value: str, out: str) -> pl.DataFrame:
    """For each row: the team's average `value` over its EARLIER games this season, shrunk toward
    REGRESS x its last-season average with a prior worth K games."""
    by = [team, "season", "position"]
    df = df.sort("week").with_columns(
        _sum=(pl.col(value).cum_sum() - pl.col(value)).over(by),
        _n=(pl.int_range(pl.len())).over(by).cast(pl.Float64))
    prev = df.group_by(by).agg(_prev=pl.col(value).mean()).with_columns(pl.col("season") + 1)
    return df.join(prev, on=by, how="left").with_columns(
        ((pl.col("_sum") + K * REGRESS * pl.col("_prev").fill_null(0.0)) / (pl.col("_n") + K)).alias(out)
    ).drop("_sum", "_n", "_prev")


def defense_ratings(pw: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    """defteam x season x week x position -> rating BEFORE that game, for every scheduled game (upcoming too)."""
    g = shrunk_before(long_games(pw, schedules), "offense", "fpoe", "offense_level")
    g = g.with_columns(resid=pl.col("fpoe") - pl.col("offense_level"))
    by = ["defteam", "season", "position"]
    played = g.sort("week").with_columns(_sum=pl.col("resid").cum_sum().over(by),
                                         _n=pl.int_range(1, pl.len() + 1).over(by).cast(pl.Float64))
    prev = g.group_by(by).agg(_prev=pl.col("resid").mean()).with_columns(pl.col("season") + 1)
    sched = defense_games(schedules).select("season", "week", "defteam")
    sched = pl.concat([sched.with_columns(position=pl.lit(p)) for p in POSITIONS])
    # as of each scheduled week: everything the defense played strictly before it this season
    out = sched.sort("week").join_asof(played.select(*by, "week", "_sum", "_n").sort("week"), on="week", by=by,
                                       strategy="backward", allow_exact_matches=False, check_sortedness=False)
    out = out.join(prev, on=by, how="left").with_columns(
        def_rating=(pl.col("_sum").fill_null(0.0) + K * REGRESS * pl.col("_prev").fill_null(0.0))
        / (pl.col("_n").fill_null(0.0) + K))
    return out.select("defteam", "season", "week", "position", "def_rating")


def build_defense_rating_features(pw: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    ratings = defense_ratings(pw, schedules)
    return pw.select("player_id", "season", "week", "position", "opponent_team").join(
        ratings.rename({"defteam": "opponent_team", "def_rating": "opp_def_rating"}),
        on=["opponent_team", "season", "week", "position"], how="left").select("player_id", "season", "week", *FEATURES)


def check(feats: pl.DataFrame, pw: pl.DataFrame) -> list[str]:
    problems = []
    if feats.height != pw.height:
        problems.append(f"{feats.height} rows vs {pw.height} player-weeks")
    share = feats.filter(pl.col("season") >= 2021)["opp_def_rating"].is_not_null().mean()
    if share < 0.95:
        problems.append(f"only {share:.0%} of 2021+ rows have a defense rating")
    return problems


def main() -> None:
    pw = pl.read_parquet(PLAYER_WEEKS_PATH)
    feats = build_defense_rating_features(pw, read_schedules())
    problems = check(feats, pw)
    for p in problems:
        print("CHECK FAILED:", p)
    if problems:
        raise SystemExit(1)
    feats.write_parquet(OUT_PATH)
    print(f"Wrote {OUT_PATH}: {feats.height:,} rows; mean |rating| {feats['opp_def_rating'].abs().mean():.2f}")


if __name__ == "__main__":
    main()
