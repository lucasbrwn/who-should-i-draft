"""Market-blend + no-cliff A/B for the draft board (2026-11-29).

Why: the 2026-11-29 grading found the board no better than ADP and worst at RB. SHAP showed one cause: Bijan
Robinson's 2026 projection drops ~50 points in one step between 65 and 75 rushing yards/game in 2025 (more
production -> lower projection), learned from ~50 elite-RB seasons. On 2026 so far (seen data) a 50/50 average
of the board and the ADP curve ranked players best of the boards checked (0.658 vs ours 0.648, ADP 0.655).

Rules (LOCKED 2026-11-29 before any of these boards was built or any result computed):
    boards    L0  current product: SeasonModel()
              M1  no cliff: SeasonModel(monotone=True). season.MONOTONE_UP inputs (last season's production:
                  yards, carries, targets, opportunity, expected TDs, points...) may only raise a projection
              B1  market blend: SeasonModel(market=0.5). Half the model, half AdpAnchor (what the player's ADP
                  slot at his position scored in the training seasons; undrafted -> position's undrafted average)
              MB  both: SeasonModel(monotone=True, market=0.5)
              the 0.5 is fixed in advance (not tuned). Every board for a season is trained on earlier seasons
              only. 2025 = seen. Team context stays in (that choice is open separately).
    metrics   mock  mock-draft edge of the sim drafter vs L0, 2021-24 (ECR opponents, 20 reps x 12 slots, same
                    seeds -> paired; src/backtest/draft_history_test.py mock_diff)
              rank  Spearman with actual season points within position on the draft pool vs L0, 2018-24
    decision  1. among M1, B1, MB the best mean mock edge is ADOPTED if its mock CI vs L0 is entirely above 0
                 and its rank CI vs L0 is not entirely below 0.
              2. else M1 is adopted as a product choice if it is not significantly worse than L0 on either
                 metric (its rule fixes a behaviour that is wrong on its face) - labelled a tie, not a model win.
                 The blends get no tie fallback (a bigger change; the earlier full ADP anchor lost badly).
              3. else L0 stays.
    reported  (no pass line) Bijan / Gibbs / McCaffrey 2026 + pick-1 by points per board; Bijan's 2026
              projection as his 2025 rushing yards/game is varied 50-95 (the cliff check); 2026 through Week 11
              (SEEN, partial season) Spearman next to ADP alone.

    python -m src.backtest.market_blend_test --boards --out DIR      (then the mock commands it prints)
    python -m src.backtest.market_blend_test --score --out DIR
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.draft_history_test import LONG_MOCK_SEASONS, LONG_RANK_SEASONS, REPS, build, md, mock_diff, rank_diff
from src.backtest.nextgen_test import so_far_2026, watch_table
from src.models.season import SeasonModel, board, season_table

VARIANTS = {"L0": {}, "M1": {"monotone": True}, "B1": {"market": 0.5}, "MB": {"monotone": True, "market": 0.5}}
CANDIDATES = ["M1", "B1", "MB"]
REPORT = Path(f"docs/reports/market_blend_test_{date.today()}.md")


def mock_commands(out: Path) -> list[str]:
    return [f"python -m src.backtest.mock_draft --board-dir {(out / v).as_posix()} --seasons {s} --reps {REPS}"
            f" --drafters sim --tag {(out / f'mock_{v}_{s}').as_posix()}" for v in VARIANTS for s in LONG_MOCK_SEASONS]


def cliff_table(data: pl.DataFrame) -> list[list]:
    train, test = data.filter(pl.col("season") < 2026), data.filter(pl.col("season") == 2026)
    bijan = test.filter(pl.col("player_display_name") == "Bijan Robinson")
    ydg = [50, 60, 65, 70, 75, 80, 87, 95]
    rows = [["board", *[f"{y} yd/g" for y in ydg]]]
    for v, kw in VARIANTS.items():
        m = SeasonModel(**kw).fit(train)
        rows.append([v, *[f"{m.predict(bijan.with_columns(rushing_yards_prev=pl.lit(float(y))))[0]:.0f}" for y in ydg]])
    return rows


def score(out: Path) -> str:
    lines = [f"# Market-blend + no-cliff A/B ({date.today()})", "", __doc__.split("\n\n")[2], ""]
    rows, res = [["board", "mock edge vs L0 (2021-24)", "by season", "rank vs L0 (2018-24)"]], {}
    for v in CANDIDATES:
        m, mlo, mhi, by = mock_diff(out, v, "L0", LONG_MOCK_SEASONS)
        r, rlo, rhi, _ = rank_diff(out, v, "L0", LONG_RANK_SEASONS)
        res[v] = dict(mlo=mlo, mhi=mhi, rlo=rlo, rhi=rhi, mean=float(np.mean(list(by.values()))))
        rows.append([v, m, ", ".join(f"{s} {d:+.0f}" for s, d in by.items()), r])
    best = max(CANDIDATES, key=lambda v: res[v]["mean"])
    if res[best]["mlo"] > 0 and not res[best]["rhi"] < 0:
        verdict = f"ADOPT {best} (significantly better mock drafts)"
    elif not res["M1"]["mhi"] < 0 and not res["M1"]["rhi"] < 0:
        verdict = "TIE - M1 (no cliff) adopted as a product choice (not significantly worse on either metric)"
    else:
        verdict = "REJECT - L0 stays"
    data = season_table()
    train, test = data.filter(pl.col("season") < 2026), data.filter(pl.col("season") == 2026)
    boards = {v: board(test.with_columns(season_b=pl.Series(SeasonModel(**kw).fit(train).predict(test))))
              for v, kw in VARIANTS.items()}
    lines += ["## Result", "", *md(rows), "", f"- best mean mock edge: {best}", f"- **{verdict}**", "",
              "## Reported (no pass line)", "", "2026 board:", "", *md(watch_table(boards)), "",
              "Cliff check - Bijan's 2026 projection as only his 2025 rushing yards/game changes:", "",
              *md(cliff_table(data)), "",
              "2026 through Week 11 (SEEN data, partial season): Spearman with points so far, market top 2x starters:",
              "", *md(so_far_2026(boards)), ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boards", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.boards:
        build(VARIANTS, LONG_RANK_SEASONS, args.out)
        print("\n".join(["", "mock drafts:", *mock_commands(args.out)]))
    if args.score:
        text = score(args.out)
        REPORT.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
