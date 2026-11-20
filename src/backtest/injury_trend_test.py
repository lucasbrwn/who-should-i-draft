"""v2 item 2 (option A): does injury HISTORY (last week's practice level, change, streak, back from a
missed game; src/features/injury_trend.py) improve the weekly product number?

Why: the 11/17 weak-points report shows Questionable players over-projected by +0.63 pts with 15%
bigger errors. The model sees this week's report but nothing about the weeks before. Daily practice
reports (Wed/Thu/Fri) aren't in the free data, so this is the week-to-week version.

Rules (LOCKED 2026-11-19 before any result was computed; Lucas chose option A):
    challenger  walk-forward boosting (tuned settings) on the current features + the 5 inj_* columns,
                shown as expected points = projection x chance he plays (same chance model as today)
    champion    current product: 1/3 blend of ours + ESPN + FantasyPros (src/backtest/expert_blend.py)
    seasons     2022-2024; 2025 is "seen" (final exam) and not used
    KEEP the new features only if BOTH:
      1. blend(challenger) vs FantasyPros "right when we disagree" is higher than blend(current) AND
         the two 95% CIs do not overlap
      2. blend(challenger) MAE is not worse than blend(current) by more than 0.02 points
    Otherwise (including any tie) the features are not added.
    REPORTED, not decisive: MAE on Questionable player-weeks only (where the weak point was).

    python -m src.backtest.injury_trend_test --season 2022   # one season's predictions (run 3 in parallel)
    python -m src.backtest.injury_trend_test                 # score (computes any missing seasons first)
"""

import argparse
from datetime import date
from pathlib import Path

import polars as pl

from src.backtest.expert_blend import SEASONS, build, head_to_head
from src.backtest.harness import run
from src.features.injury_trend import COLUMNS, build_injury_trend_features
from src.features.team import read_schedules
from src.ingest.player_weeks import INJURIES_DIR, read_dir
from src.models.boosting import TUNED_PATH, BoostingModel
from src.models.play_chance import PlayChance, game_day_pool

FEATURES_PATH = Path("data/processed/features.parquet")
PLAYER_WEEKS_PATH = Path("data/processed/player_weeks.parquet")
CACHE = Path("data/processed")
REPORT_DIR = Path("docs/reports")
RATE_POOL = [2021, 2022, 2023, 2024]
KEY = ["player_id", "season", "week"]


def challenger_predictions(season: int) -> pl.DataFrame:
    path = CACHE / f"weekly_predictions_injtrend_{season}.parquet"
    if not path.exists():
        feats = pl.read_parquet(FEATURES_PATH).filter(pl.col("season") <= season)
        pw = pl.read_parquet(PLAYER_WEEKS_PATH).filter(pl.col("season") <= season)
        seasons = sorted(feats["season"].unique().to_list())
        trend = build_injury_trend_features(pw, read_dir(INJURIES_DIR, "injuries", seasons))
        feats = feats.join(trend, on=KEY, how="left")
        assert all(c in feats.columns for c in COLUMNS) and feats["inj_level"].null_count() == 0, "inj_* missing"
        res = run(BoostingModel(tuned=TUNED_PATH, name="boosting_injtrend"), feats, [season])
        res.write_parquet(path)
    res = pl.read_parquet(path)
    info = pl.read_parquet(FEATURES_PATH).select(*KEY, "depth_rank", "report_status", "practice_code", "years_exp")
    res = res.join(info, on=KEY, how="left")
    chance = PlayChance().fit(game_day_pool([s for s in RATE_POOL if s != season], read_schedules()))
    return chance.rates(res).select(*KEY, challenger=pl.col("pred") * pl.col("p_play"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", type=int, default=None, help="only compute this season's predictions")
    args = ap.parse_args()
    if args.season:
        challenger_predictions(args.season)
        return
    ch = pl.concat([challenger_predictions(s) for s in SEASONS])
    status = pl.read_parquet(FEATURES_PATH).select(*KEY, "report_status")
    frame = (build(SEASONS).join(ch, on=KEY, how="left").join(status, on=KEY, how="left")
             .with_columns(blend_new=pl.mean_horizontal("challenger", "espn_proj", "fp_pts")))
    lines = [f"# Injury trend features vs current model, {SEASONS} ({date.today()})", "",
             __doc__.split("\n\n")[2], "",
             "| version | vs FantasyPros: disagreements | right [95% CI] | vs ESPN: disagreements | right [95% CI] |",
             "| --- | --- | --- | --- | --- |"]
    res = {}
    for name in ["blend_new", "blend", "challenger", "expected"]:
        fp, es = head_to_head(frame, "fp_rank", name), head_to_head(frame, "espn_rank", name)
        res[name] = fp
        lines.append(f"| {name} | {fp[0]} | **{fp[1]:.1%}** [{fp[2]:.1%}, {fp[3]:.1%}] "
                     f"| {es[0]} | **{es[1]:.1%}** [{es[2]:.1%}, {es[3]:.1%}] |")
    full = frame.drop_nulls(["expected", "challenger", "espn_proj", "fp_pts", "actual"])
    cols = ["blend_new", "blend", "challenger", "expected"]
    mae = lambda df, c: (df[c] - df["actual"]).abs().mean()  # noqa: E731
    q = frame.filter(pl.col("report_status") == "Questionable").drop_nulls(["expected", "challenger", "actual"])
    (_, nw, nlo, _), (_, ow, _, ohi) = res["blend_new"], res["blend"]
    rule1 = nw > ow and nlo > ohi
    rule2 = mae(full, "blend_new") - mae(full, "blend") <= 0.02
    lines += ["", f"MAE on {full.height:,} player-weeks with every source: " + ", ".join(f"{c} {mae(full, c):.3f}" for c in cols),
              "", f"Questionable only ({q.height} player-weeks, reported, not decisive): "
              f"ours {mae(q, 'expected'):.3f} / with trend {mae(q, 'challenger'):.3f}; "
              f"bias ours {(q['expected'] - q['actual']).mean():+.2f} / with trend {(q['challenger'] - q['actual']).mean():+.2f}",
              "", f"- Rule 1 (higher win rate, CIs don't overlap): {'PASS' if rule1 else 'FAIL'}",
              f"- Rule 2 (blend MAE not worse by > 0.02): {'PASS' if rule2 else 'FAIL'} ({mae(full, 'blend_new') - mae(full, 'blend'):+.3f})",
              f"- **Verdict: {'KEEP the injury trend features' if rule1 and rule2 else 'REJECT - features not added'}**"]
    path = REPORT_DIR / f"injury_trend_test_{date.today()}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
