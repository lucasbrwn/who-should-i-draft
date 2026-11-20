"""Injury trend across weeks (v2 item 2, option A, Lucas 2026-11-19).

nflverse keeps one practice status per player-week (the week's last report), so a Wed->Thu->Fri trend
isn't available for free. What IS available: how this week's report compares with the previous weeks.
The model already sees THIS week's report_status / practice_code; these add the history:

    inj_level        this week's practice level: 0 not listed, 1 full, 2 limited, 3 did not practice
                     (listed with no practice entry: 3 if Out/Doubtful, else 1)
    inj_prev_level   the same for his team's previous game week (0 if not listed)
    inj_change       inj_level - inj_prev_level (negative = getting healthier)
    inj_streak       team games in a row he's been listed, including this one (0 if not listed now)
    inj_missed_last  1 if his team played the previous week and he didn't (back from an absence)

Every input is known before kickoff: this week's final report comes out before the game, and the
rest is earlier weeks. Regular season only (playoff reports are a different week numbering).
"""

import polars as pl

KEY = ["player_id", "season", "week"]
LEVEL = {"FP": 1, "LP": 2, "DNP": 3}
COLUMNS = ["inj_level", "inj_prev_level", "inj_change", "inj_streak", "inj_missed_last"]


def report_levels(injuries: pl.DataFrame) -> pl.DataFrame:
    """One row per listed player-week: player_id, season, week, level (1-3)."""
    rep = injuries.filter(pl.col("game_type") == "REG").select(
        player_id=pl.col("gsis_id"), season=pl.col("season").cast(pl.Int32), week=pl.col("week").cast(pl.Int32),
        level=pl.col("practice_code").cast(pl.String).replace_strict(LEVEL, default=None, return_dtype=pl.Int32),
        status=pl.col("report_status").cast(pl.String), )
    return rep.drop_nulls("player_id").with_columns(
        level=pl.when(pl.col("level").is_not_null()).then("level")
        .when(pl.col("status").is_in(["Out", "Doubtful"])).then(3).otherwise(1)
    ).unique(KEY, keep="last").select(*KEY, "level")


def build_injury_trend_features(pw: pl.DataFrame, injuries: pl.DataFrame) -> pl.DataFrame:
    """pw: player-week rows (player_id, season, week, team), including upcoming rows for live use."""
    levels = report_levels(injuries)
    # each team's game weeks in order (from the rows we have), so bye weeks don't break a streak
    games = (pw.select("season", "team", "week").unique().sort("season", "team", "week")
             .with_columns(game_no=pl.int_range(pl.len()).over("season", "team"),
                           prev_week=pl.col("week").shift(1).over("season", "team")))
    rows = pw.select(*KEY, "team").join(games, on=["season", "team", "week"], how="left")

    # streak: walk back through his team's earlier games while he's listed
    listed = (rows.select("player_id", "season", "team").unique()
              .join(games, on=["season", "team"]).join(levels, on=KEY, how="inner")
              .sort("player_id", "season", "game_no")
              .with_columns(run=(pl.col("game_no") - pl.int_range(pl.len()).over("player_id", "season", "team")))
              .with_columns(inj_streak=pl.int_range(1, pl.len() + 1).over("player_id", "season", "team", "run"))
              .select(*KEY, "inj_streak").unique(KEY))
    played = pw.select("player_id", "season", prev_week="week").unique().with_columns(played_prev=pl.lit(True))
    prev = levels.rename({"week": "prev_week", "level": "inj_prev_level"})

    out = (rows.join(levels.rename({"level": "inj_level"}), on=KEY, how="left")
           .join(prev, on=["player_id", "season", "prev_week"], how="left")
           .join(listed, on=KEY, how="left")
           .join(played, on=["player_id", "season", "prev_week"], how="left")
           .with_columns(pl.col("inj_level", "inj_prev_level", "inj_streak").fill_null(0))
           .with_columns(inj_change=pl.col("inj_level") - pl.col("inj_prev_level"),
                         inj_missed_last=(pl.col("prev_week").is_not_null() & pl.col("played_prev").is_null()).cast(pl.Int32)))
    return out.select(*KEY, *COLUMNS).with_columns(pl.col(COLUMNS).cast(pl.Float64))
