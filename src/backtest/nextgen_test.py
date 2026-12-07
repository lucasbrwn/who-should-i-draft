"""Next Gen Stats A/B: does player-tracking data from last season improve the draft board? (2026-11-29)

Why: the 2026-11-29 grading found the board no better than ADP, worst at RB (2025 exam: 35.9% vs ADP at RB;
2026 so far: closer than ADP on 3 of 15 big RB disagreements). The board sees mostly volume, so it can't
separate a back's talent from his situation (Lucas: "bijan is honestly a better rb just on a worse team").
Next Gen Stats measures the player apart from his blockers and defenders (src/ingest/nextgen.py).

Rules (LOCKED 2026-11-29 before any board with Next Gen Stats was built or any result computed):
    boards    L0  current product: SeasonModel()                (no Next Gen Stats)
              N1  L0 + last season's Next Gen Stats: SeasonModel(ngs=True)
              T2  team context dropped: SeasonModel(drop=TEAM_CONTEXT)   (team-context A/B winner, decision
                  still open with Lucas)
              N2  T2 + Next Gen Stats: SeasonModel(drop=TEAM_CONTEXT, ngs=True)
              every board for a season is trained on earlier seasons only. 2025 = seen. NGS starts in 2016, so
              its inputs exist for boards from 2017 (the 2016 training rows are blank, as for any missing input).
    metrics   mock  mock-draft edge of the sim drafter, 2021-24 (ECR opponents, 20 reps x 12 slots, same seeds
                    -> paired; src/backtest/draft_history_test.py mock_diff)
              rank  Spearman with actual season points within position on the draft pool, 2018-24
    decision  1. PRIMARY  N1 vs L0: Next Gen Stats ADOPTED if the mock CI is entirely above 0 and the rank CI
                 is not entirely below 0. Else REJECTED (a tie is a reject: the inputs are new complexity).
              2. N2 vs T2: same rule, reported, so the open team-context choice is made knowing whether Next
                 Gen Stats helps in that world too. It does not change rule 1.
    reported  (no pass line) Bijan / Gibbs / McCaffrey 2026 projections + RB rank and pick-1 by points on each
              board; RB-only mock-free check: rank Spearman for RBs alone, 2018-24; 2026 through Week 11
              (SEEN data, partial season): Spearman with points so far within position on the market top 2x
              starters, next to ADP alone.

    python -m src.backtest.nextgen_test --boards --out DIR      (then the mock commands it prints)
    python -m src.backtest.nextgen_test --score --out DIR
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.draft_history_test import LONG_MOCK_SEASONS, LONG_RANK_SEASONS, REPS, build, md, mock_diff, rank_diff
from src.models.season import PLAYER_WEEKS_PATH, TEAM_CONTEXT, SeasonModel, board, season_table

VARIANTS = {"L0": {}, "N1": {"ngs": True}, "T2": {"drop": tuple(TEAM_CONTEXT)},
            "N2": {"drop": tuple(TEAM_CONTEXT), "ngs": True}}
PAIRS = [("N1", "L0"), ("N2", "T2")]
REPORT = Path(f"docs/reports/nextgen_test_{date.today()}.md")
WATCH = ["Bijan Robinson", "Jahmyr Gibbs", "Christian McCaffrey"]
STARTERS = {"QB": 24, "RB": 36, "WR": 48, "TE": 18}


def mock_commands(out: Path) -> list[str]:
    return [f"python -m src.backtest.mock_draft --board-dir {(out / v).as_posix()} --seasons {s} --reps {REPS}"
            f" --drafters sim --tag {(out / f'mock_{v}_{s}').as_posix()}" for v in VARIANTS for s in LONG_MOCK_SEASONS]


def board_2026(data: pl.DataFrame) -> dict[str, pl.DataFrame]:
    train, test = data.filter(pl.col("season") < 2026), data.filter(pl.col("season") == 2026)
    return {v: board(test.with_columns(season_b=pl.Series(SeasonModel(**kw).fit(train).predict(test))))
            for v, kw in VARIANTS.items()}


def watch_table(boards: dict[str, pl.DataFrame]) -> list[list]:
    rows = [["board", *[f"{n.split()[0]} (RB rank)" for n in WATCH], "pick-1 by points"]]
    for v, b in boards.items():
        rb = b.filter(pl.col("position") == "RB").sort("season_b", descending=True).with_row_index("r", 1)
        cells = []
        for n in WATCH:
            hit = rb.filter(pl.col("player_display_name") == n)
            cells.append(f"{hit['season_b'].item():.0f} (RB{hit['r'].item()})" if hit.height else "-")
        rows.append([v, *cells, b.sort("season_b", descending=True)["player_display_name"][0]])
    return rows


def so_far_2026(boards: dict[str, pl.DataFrame]) -> list[list]:
    pw = pl.read_parquet(PLAYER_WEEKS_PATH).filter(pl.col("season") == 2026, pl.col("week") <= 11)
    pts = pw.group_by("player_id").agg(pts=pl.col("fantasy_points_ppr").sum())
    rows = [["board", *STARTERS, "avg"]]
    for v, b in {**boards, "ADP alone": boards["L0"].with_columns(season_b=-pl.col("adp"))}.items():
        d = b.filter(pl.col("adp").is_not_null()).join(pts, on="player_id", how="left").with_columns(pl.col("pts").fill_null(0.0))
        r = [d.filter(pl.col("position") == p).sort("adp").head(2 * n).select(pl.corr("season_b", "pts", method="spearman")).item()
             for p, n in STARTERS.items()]
        rows.append([v, *[f"{x:.3f}" for x in r], f"{np.mean(r):.3f}"])
    return rows


def score(out: Path) -> str:
    lines = [f"# Next Gen Stats A/B ({date.today()})", "", __doc__.split("\n\n")[2], ""]
    rows = [["comparison", "mock edge (2021-24)", "by season", "rank (2018-24)", "RB rank only"]]
    verdicts = {}
    for a, b in PAIRS:
        m, mlo, _, by = mock_diff(out, a, b, LONG_MOCK_SEASONS)
        r, _, rhi, cells = rank_diff(out, a, b, LONG_RANK_SEASONS)
        rb = cells.filter(pl.col("position") == "RB")
        rows.append([f"{a} - {b}", m, ", ".join(f"{s} {d:+.0f}" for s, d in by.items()), r,
                     f"{(rb[a] - rb[b]).mean():+.3f} (mean of {rb.height} seasons)"])
        verdicts[(a, b)] = mlo > 0 and not rhi < 0
    v1 = "ADOPT Next Gen Stats (N1 significantly better mock drafts)" if verdicts[("N1", "L0")] else \
        "REJECT - Next Gen Stats not used (N1 not significantly better than L0)"
    v2 = "helps" if verdicts[("N2", "T2")] else "does not significantly help"
    boards = board_2026(season_table())
    lines += ["## Result", "", *md(rows), "", f"1. **{v1}**",
              f"2. With team context dropped (N2 vs T2), Next Gen Stats {v2} (reported; informs the team-context choice)",
              "", "## Reported (no pass line)", "", "2026 board:", "", *md(watch_table(boards)), "",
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
