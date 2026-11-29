"""Team-context A/B: stop team signals stacking into a huge cut for an elite player (2026-11-29).

Why: the 2026 board has Bijan Robinson (ADP 2, RB2) as RB19 (~180 pts). The season model stacks six Atlanta
signals (backup QB starting, new head coach, new starting QB, Week 1 implied total 17, win total 7.5, a new RB
arriving). Through Week 11 he is RB4 (RB5 per game). Lucas: "its the right analysis, but not the right output
... Its too harsh to assume that he is going to have a rb19 caliber year."

Rules (LOCKED 2026-11-29 before any result was computed):
    boards    L0  current product (SeasonModel(), data from 2015, trained from 2016)
              T1  team context capped: SeasonModel(team_cap=0.10). Team inputs (season.TEAM_CONTEXT) may move a
                  projection at most 10% from the same player's projection with his team set to typical
              T2  team context dropped: SeasonModel(drop=TEAM_CONTEXT)
              every board for a season is trained on earlier seasons only. 2025 = seen.
    metrics   mock  mock-draft edge of the sim drafter vs L0, 2021-24 (ECR opponents, 20 reps x 12 slots,
                    same seeds -> paired; src/backtest/draft_history_test.py mock_diff)
              rank  Spearman with actual season points within position on the draft pool vs L0, 2018-24
    decision  1. best mean mock edge of T1/T2 ADOPTED if its mock CI vs L0 is entirely above 0 and its rank CI
                 is not entirely below 0.
              2. else T1 adopted as a product choice if not significantly worse than L0 on either metric (it
                 keeps the team information but stops the pile-on) - labelled a tie; else T2 on the same
                 condition; else L0 stays.
    reported  (no pass line) Bijan 2026 projection + RB rank on each board; "sunk elites" per board 2018-24:
              players with an ADP rank of 1-6 at their position projected outside their position's top 12,
              with their actual finish.

    python -m src.backtest.team_context_test --boards --out DIR      (then the mock commands it prints)
    python -m src.backtest.team_context_test --score --out DIR
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.draft_history_test import LONG_MOCK_SEASONS, LONG_RANK_SEASONS, REPS, build, md, mock_diff, rank_diff
from src.models.season import TEAM_CONTEXT, SeasonModel, board, season_table

VARIANTS = {"L0": {}, "T1": {"team_cap": 0.10}, "T2": {"drop": tuple(TEAM_CONTEXT)}}
REPORT = Path(f"docs/reports/team_context_test_{date.today()}.md")


def mock_commands(out: Path) -> list[str]:
    return [f"python -m src.backtest.mock_draft --board-dir {(out / v).as_posix()} --seasons {s} --reps {REPS}"
            f" --drafters sim --tag {(out / f'mock_{v}_{s}').as_posix()}" for v in VARIANTS for s in LONG_MOCK_SEASONS]


def sunk_elites(out: Path, name: str) -> tuple[int, list[str]]:
    n, ex = 0, []
    for s in LONG_RANK_SEASONS:
        b = pl.read_parquet(out / name / f"board_{s}.parquet").with_columns(
            adp_rank=pl.col("adp").rank("ordinal").over("position"),
            proj_rank=pl.col("season_b").rank("ordinal", descending=True).over("position"),
            actual_rank=pl.col("actual").rank("ordinal", descending=True).over("position"))
        sunk = b.filter(pl.col("adp_rank") <= 6, pl.col("proj_rank") > 12)
        n += sunk.height
        ex += [f"{s} {r['player_display_name']} ({r['position']}: ADP {r['position']}{r['adp_rank']}, "
               f"projected {r['position']}{r['proj_rank']}, finished {r['position']}{r['actual_rank']})"
               for r in sunk.iter_rows(named=True)]
    return n, ex


def bijan_2026() -> list[list]:
    data = season_table()
    train, test = data.filter(pl.col("season") < 2026), data.filter(pl.col("season") == 2026)
    rows = [["board", "Bijan projection", "RB rank", "Gibbs projection", "pick-1 by points"]]
    for v, kw in VARIANTS.items():
        b = board(test.with_columns(season_b=pl.Series(SeasonModel(**kw).fit(train).predict(test))))
        rb = b.filter(pl.col("position") == "RB").sort("season_b", descending=True).with_row_index("r", 1)
        bij = rb.filter(pl.col("player_display_name") == "Bijan Robinson").row(0, named=True)
        gib = rb.filter(pl.col("player_display_name") == "Jahmyr Gibbs").row(0, named=True)
        top = b.sort("season_b", descending=True).row(0, named=True)
        rows.append([v, f"{bij['season_b']:.0f}", f"RB{bij['r']}", f"{gib['season_b']:.0f}", top["player_display_name"]])
    return rows


def score(out: Path) -> str:
    lines = [f"# Team-context A/B ({date.today()})", "", __doc__.split("\n\n")[2], ""]
    rows, res = [["board", "mock edge vs L0 (2021-24)", "by season", "rank vs L0 (2018-24)"]], {}
    for v in ["T1", "T2"]:
        m, mlo, mhi, by = mock_diff(out, v, "L0", LONG_MOCK_SEASONS)
        r, rlo, rhi, _ = rank_diff(out, v, "L0", LONG_RANK_SEASONS)
        res[v] = dict(mlo=mlo, mhi=mhi, rlo=rlo, rhi=rhi, mean=float(np.mean(list(by.values()))))
        rows.append([v, m, ", ".join(f"{s} {d:+.0f}" for s, d in by.items()), r])
    best = max(res, key=lambda v: res[v]["mean"])
    if res[best]["mlo"] > 0 and not res[best]["rhi"] < 0:
        verdict = f"ADOPT {best} (significantly better mock drafts)"
    else:
        chosen = next((v for v in ["T1", "T2"] if not res[v]["mhi"] < 0 and not res[v]["rhi"] < 0), "L0")
        verdict = (f"TIE - {chosen} adopted as a product choice (not significantly worse on either metric)"
                   if chosen != "L0" else "REJECT - L0 stays")
    lines += ["## Result", "", *md(rows), "", f"- best mean mock edge: {best}", f"- **{verdict}**", "",
              "## Reported (no pass line)", "", "Bijan Robinson, 2026 board:", "", *md(bijan_2026()), "",
              "Sunk elites (ADP top 6 at the position, projected outside the top 12), 2018-24:", ""]
    for v in VARIANTS:
        n, ex = sunk_elites(out, v)
        lines.append(f"- {v}: {n}" + (": " + "; ".join(ex[:8]) if ex else ""))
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
