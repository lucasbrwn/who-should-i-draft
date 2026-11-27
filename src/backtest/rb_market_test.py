"""D1 (2026-11-27): RB draft rankings lean on the market.

Why: RBs are the board's measured weak spot. 2025 final exam, board vs ADP close pairs: RB 35.9% "right
when we disagree" (WR 52%, TE 73%); dev vs ECR RB 46%. The crowd knows backfield roles better than our
stats do (SCRUM-59 audit, Lucas's 11/27 mock draft: bench full of weak RBs).

Rules (LOCKED 2026-11-27 before any result was computed; Lucas: "Lets do it"):
    challenger  RB season points on the board = 50/50 average of the season model (season_b) and an
                ADP-implied number: ADP position rank -> actual season PPR points, isotonic (more ADP rank =
                fewer points), fit on EARLIER seasons only (2022 board learns from 2021, 2023 from 2021-22,
                2024 from 2021-23). Weight 0.5 fixed in advance (nothing tuned). RBs without ADP keep
                season_b. QB / WR / TE unchanged.
    champion    the current board (season model B), rebuilt here the same way into a scratch folder.
    seasons     2022-2024 (2025 is "seen": final exam).
    KEEP the RB market lean only if BOTH:
      1. mock draft (src/backtest/mock_draft.py, 12 teams standard PPR, 10 reps x 12 slots): the sim
         drafter's edge with the new board minus with the current board, paired on the same drafts,
         95% CI entirely above 0. (The ADP drafter and the ECR opponents don't read the board, so this
         is also the change in sim's edge over the ADP drafter.)
      2. close pairs vs ECR (src/backtest/vs_consensus.py): RB "right when we disagree" does not drop by
         more than 2 points.
    Otherwise (including any tie) the current board stays.

    python -m src.backtest.rb_market_test            # boards + rule 2 + the mock commands to run
    python -m src.backtest.rb_market_test --mock     # rule 1 + verdict, after the mock runs finish
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

import src.backtest.vs_consensus as vc
from src.backtest.harness import bootstrap
from src.models.season import SeasonModel, board, season_table

EVAL_SEASONS = [2022, 2023, 2024]
WEIGHT = 0.5
SCRATCH = Path("data/processed/season_projections/rb_market_test")
DIRS = {"current": SCRATCH / "current", "rb_market": SCRATCH / "rb_market"}
REPORT_DIR = Path("docs/reports")
REPORT = REPORT_DIR / "rb_market_test_2026-11-27.md"


def adp_points(train: pl.DataFrame) -> IsotonicRegression:
    """RB ADP position rank -> actual season points, learned from the training seasons."""
    rb = train.filter((pl.col("position") == "RB") & pl.col("adp_pos_rank").is_not_null() & pl.col("actual").is_not_null())
    return IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
        rb["adp_pos_rank"].to_numpy().astype(float), rb["actual"].to_numpy().astype(float))


def lean_on_market(test: pl.DataFrame, iso: IsotonicRegression) -> pl.DataFrame:
    rank = test["adp_pos_rank"].to_numpy().astype(float)
    has = ~np.isnan(rank)
    market = np.full(len(rank), np.nan)
    market[has] = iso.predict(rank[has])
    is_rb = (test["position"] == "RB").to_numpy()
    new = test["season_b"].to_numpy().astype(float).copy()
    use = is_rb & has
    new[use] = WEIGHT * new[use] + (1 - WEIGHT) * market[use]
    return test.with_columns(season_b=pl.Series(new))


def build_boards() -> None:
    data = season_table()
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    for season in EVAL_SEASONS:
        train, test = data.filter(pl.col("season") < season), data.filter(pl.col("season") == season)
        test = test.with_columns(season_b=pl.Series(SeasonModel().fit(train).predict(test)))
        board(test).write_parquet(DIRS["current"] / f"board_{season}.parquet")
        new = lean_on_market(test, adp_points(train))
        board(new).write_parquet(DIRS["rb_market"] / f"board_{season}.parquet")
        moved = (new["season_b"] - test["season_b"]).abs()
        print(f"{season}: boards written; RBs moved by {moved.filter(test['position'] == 'RB').mean():.1f} pts on average",
              flush=True)


def rule2() -> list[str]:
    res, lines = {}, ["| board | RB close pairs | we disagree | **RB right when we disagree** [95% CI] | all positions |",
                      "| --- | --- | --- | --- | --- |"]
    for name, d in DIRS.items():
        vc.OUT_DIR = d  # vs_consensus reads board_{season}.parquet from here
        rows, _, _ = vc.run("ecr", "season_b")
        rb = next(r for r in rows if r["group"] == "RB")
        res[name] = rb
        lines.append(f"| {name} | {rb['pairs']} | {rb['disagree']} | **{rb['win_rate']:.1%}** [{rb['lo']:.1%}, {rb['hi']:.1%}] "
                     f"| {rows[0]['win_rate']:.1%} |")
    drop = res["current"]["win_rate"] - res["rb_market"]["win_rate"]
    ok = drop <= 0.02
    lines += ["", f"- Rule 2 (RB win rate drops by no more than 2 pts): {'PASS' if ok else 'FAIL'} (change {-drop:+.1%})"]
    return lines


def rule1() -> tuple[list[str], bool]:
    a = pl.read_parquet(REPORT_DIR / "mock_draft_rb_market.parquet").filter(pl.col("drafter") == "sim")
    b = pl.read_parquet(REPORT_DIR / "mock_draft_rb_current.parquet").filter(pl.col("drafter") == "sim")
    j = a.join(b, on=["season", "slot", "rep"], suffix="_cur")
    ci = bootstrap((j["edge"] - j["edge_cur"]).to_numpy())
    by_season = j.group_by("season").agg((pl.col("edge") - pl.col("edge_cur")).mean().round(1).alias("d")).sort("season")
    ok = ci.low > 0
    return ([f"- Rule 1 mock draft, sim edge with the RB-market board minus the current board ({j.height} paired drafts): {ci}",
             "  by season: " + ", ".join(f"{s} {d:+.1f}" for s, d in by_season.rows()),
             f"- Rule 1: {'PASS' if ok else 'FAIL'} (needs the CI entirely above 0)"], ok)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mock", action="store_true", help="score rule 1 from the finished mock runs and give the verdict")
    args = ap.parse_args()
    if args.mock:
        text = REPORT.read_text(encoding="utf-8")
        lines, ok1 = rule1()
        ok2 = "Rule 2 (RB win rate drops by no more than 2 pts): PASS" in text
        verdict = "KEEP the RB market lean" if ok1 and ok2 else "REJECT, current board stays"
        text += "\n" + "\n".join([*lines, f"- **Verdict: {verdict}**"]) + "\n"
    else:
        build_boards()
        text = "\n".join([f"# D1: RB rankings lean on the market vs current draft board, {EVAL_SEASONS} ({date.today()})",
                          "", __doc__.split("\n\n")[2], "", *rule2()]) + "\n"
        print("\nNext, the mock drafts (6 in parallel), then --mock:")
        for name, d in DIRS.items():
            for s in EVAL_SEASONS:
                print(f"  python -m src.backtest.mock_draft --board-dir {d.as_posix()} --seasons {s} "
                      f"--tag ../../{SCRATCH.as_posix()}/part_{name}_{s}")
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
