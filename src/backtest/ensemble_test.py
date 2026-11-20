"""v2 item 4: average our two models (ridge + boosting) before blending with the experts.

Why: averaging is the one thing that has worked all project (the 1/3 expert blend). Ridge and boosting
make different kinds of mistakes (straight-line vs tree splits), so their average can beat either
alone, the same way the expert blend beats each source. No new data or inputs.

Rules (LOCKED 2026-11-19 before any result was computed; Lucas: "go"):
    challenger  ensemble = plain 50/50 average of ridge and boosting points-if-he-plays (walk-forward,
                same features, each week trained on earlier weeks only), x chance he plays.
                EQUAL WEIGHTS fixed in advance (nothing fitted, so nothing can overfit).
    champion    current product: 1/3 blend of boosting + ESPN + FantasyPros
    seasons     2022-2024; 2025 is "seen" (final exam) and not used
    KEEP the ensemble only if BOTH:
      1. blend(ensemble) vs FantasyPros "right when we disagree" is higher than blend(current) AND
         the two 95% CIs do not overlap
      2. blend(ensemble) MAE is not worse than blend(current) by more than 0.02 points
    Otherwise (including any tie) boosting alone stays.

    python -m src.backtest.ensemble_test --season 2022   # one season's ridge predictions (run 3 in parallel)
    python -m src.backtest.ensemble_test                 # score
"""

import argparse
from datetime import date
from pathlib import Path

import polars as pl

from src.backtest.expert_blend import SEASONS, build, head_to_head
from src.backtest.harness import run
from src.backtest.vs_espn import our_predictions
from src.models.ridge import RidgeModel

FEATURES_PATH = Path("data/processed/features.parquet")
CACHE = Path("data/processed")
REPORT_DIR = Path("docs/reports")
KEY = ["player_id", "season", "week"]


def ridge_predictions(season: int) -> pl.DataFrame:
    path = CACHE / f"weekly_predictions_ridge_{season}.parquet"
    if not path.exists():
        feats = pl.read_parquet(FEATURES_PATH).filter(pl.col("season") <= season)
        run(RidgeModel(), feats, [season]).write_parquet(path)
    return pl.read_parquet(path).select(*KEY, pred_ridge="pred")


def ensemble(season: int) -> pl.DataFrame:
    ours = our_predictions(season).select(*KEY, "pred", "p_play")   # boosting, same chance model as the product
    return ours.join(ridge_predictions(season), on=KEY, how="left").select(
        *KEY, pred_ridge="pred_ridge",
        ens=(pl.mean_horizontal("pred", "pred_ridge")) * pl.col("p_play"),
        ridge_exp=pl.col("pred_ridge") * pl.col("p_play"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", type=int, default=None, help="only compute this season's ridge predictions")
    args = ap.parse_args()
    if args.season:
        ridge_predictions(args.season)
        return
    ens = pl.concat([ensemble(s) for s in SEASONS])
    assert ens["pred_ridge"].null_count() == 0, "ridge prediction missing for some player-weeks"
    frame = build(SEASONS).join(ens, on=KEY, how="left").with_columns(
        blend_new=pl.mean_horizontal("ens", "espn_proj", "fp_pts"))
    lines = [f"# Ridge + boosting average vs boosting alone, {SEASONS} ({date.today()})", "",
             __doc__.split("\n\n")[2], "",
             "| version | vs FantasyPros: disagreements | right [95% CI] | vs ESPN: disagreements | right [95% CI] |",
             "| --- | --- | --- | --- | --- |"]
    cols = ["blend_new", "blend", "ens", "expected", "ridge_exp"]
    res = {}
    for name in cols:
        fp, es = head_to_head(frame, "fp_rank", name), head_to_head(frame, "espn_rank", name)
        res[name] = fp
        lines.append(f"| {name} | {fp[0]} | **{fp[1]:.1%}** [{fp[2]:.1%}, {fp[3]:.1%}] "
                     f"| {es[0]} | **{es[1]:.1%}** [{es[2]:.1%}, {es[3]:.1%}] |")
    full = frame.drop_nulls(["expected", "ens", "espn_proj", "fp_pts", "actual"])
    mae = lambda c: (full[c] - full["actual"]).abs().mean()  # noqa: E731
    (_, nw, nlo, _), (_, ow, _, ohi) = res["blend_new"], res["blend"]
    rule1 = nw > ow and nlo > ohi
    rule2 = mae("blend_new") - mae("blend") <= 0.02
    lines += ["", f"MAE on {full.height:,} player-weeks with every source: " + ", ".join(f"{c} {mae(c):.3f}" for c in cols),
              "", f"- Rule 1 (higher win rate, CIs don't overlap): {'PASS' if rule1 else 'FAIL'}",
              f"- Rule 2 (blend MAE not worse by > 0.02): {'PASS' if rule2 else 'FAIL'} ({mae('blend_new') - mae('blend'):+.3f})",
              f"- **Verdict: {'KEEP the ridge + boosting average' if rule1 and rule2 else 'REJECT - boosting alone stays'}**"]
    path = REPORT_DIR / f"ensemble_test_{date.today()}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
