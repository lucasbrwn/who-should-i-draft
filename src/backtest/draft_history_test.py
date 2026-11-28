"""Draft rankings A/B: longer history + top-of-board fixes (2026-11-27).

Why: the 2026 board recommends Amon-Ra St. Brown (ADP 8) at pick 1 and has Bijan Robinson (ADP 2) as RB15.
Diagnosis: ADP is the season model's strongest input by far, but with ~2,900 training rows (2021-25) the
trees treat ADP 1-10 as one bucket, so the order of the elite comes from minor inputs; and one Week 1 game's
implied total (ATL: 17, backup QB) costs Bijan ~21 points. Lucas: "Amon-Ra should never be the recommended
#1 pick in any world... lets try and figure out whats going on here"; on the plan: "do whatever you recommend".

Rules (LOCKED 2026-11-27 before any result was computed):
    worlds      CUR   the current product: data from 2020, season model trained from 2021
                LONG  data from 2015 (same nflverse sources + FantasyPros ADP 2015-19), season model from 2016,
                      targets of 16-game seasons (<= 2020) scaled to 17 games. Built in a separate copy of the
                      project, so the product is untouched until a verdict.
    boards      C0  current recipe in CUR                  L0  current recipe in LONG
                L1  L0 without the Week 1 implied total    L2  L0 anchored on ADP (SeasonModel(anchor=True))
                L3  L1 + L2
                every board for a season is trained on earlier seasons only (walk-forward). 2025 = seen.
    metrics     mock   mock-draft edge of the sim drafter (src/backtest/mock_draft.py, standard PPR, 12 teams,
                       ECR opponents, 20 reps x 12 slots per season, same seeds for every board -> paired).
                       ECR snapshots exist from 2021, so: 2022-24 for C0 vs L0, 2021-24 for L* vs L0.
                rank   Spearman with actual season points within position on the draft pool (season.evaluate),
                       CI over season x position cells. 2022-24 for C0 vs L0, 2018-24 for L* vs L0.
                reported, no pass line: first round (mean actual points of each board's top 12 by VOR) and
                       sanity (how many of each board's top 12 had ADP 25+ or none).
    step 1      LONG replaces CUR unless L0 is significantly WORSE than C0 on mock or rank (CI entirely below 0).
                (More data is the expected-good default and is what makes the stronger tests possible; it must
                not hurt.) If step 1 fails, the product keeps CUR and the fixes get re-tested there.
    step 2      among L1, L2, L3, the one with the highest mean mock edge over L0 is ADOPTED if its mock CI vs
                L0 is entirely above 0 and its rank CI vs L0 is not entirely below 0.
                If none passes: L3 is adopted as a product choice if it is not significantly worse than L0 on
                either metric (else L2 on the same condition, else L0 stays) - labelled a tie, not a model win.
                (Agreed with Lucas beforehand: equal accuracy with a market-consistent top is the better product.)

    python -m src.backtest.draft_history_test --boards current --out DIR   (in the product folder)
    python -m src.backtest.draft_history_test --boards long --out DIR      (in the LONG copy)
    ... mock drafts (commands printed) ...
    python -m src.backtest.draft_history_test --score --out DIR
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.harness import bootstrap
from src.draft.vor import vor_board
from src.models.season import POSITIONS, SeasonModel, board, evaluate, season_table
from src.scoring.config import PRESETS

VARIANTS = {"L0": {}, "L1": {"drop": ("implied_total",)}, "L2": {"anchor": True},
            "L3": {"drop": ("implied_total",), "anchor": True}}
CUR_SEASONS = [2022, 2023, 2024]
LONG_RANK_SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
LONG_MOCK_SEASONS = [2021, 2022, 2023, 2024]
REPS = 20
REPORT = Path(f"docs/reports/draft_history_test_{date.today()}.md")


def build(names: dict[str, dict], seasons: list[int], out: Path) -> None:
    data = season_table()
    for season in seasons:
        train, test = data.filter(pl.col("season") < season), data.filter(pl.col("season") == season)
        for name, kw in names.items():
            (out / name).mkdir(parents=True, exist_ok=True)
            b = board(test.with_columns(season_b=pl.Series(SeasonModel(**kw).fit(train).predict(test))))
            b.write_parquet(out / name / f"board_{season}.parquet")
        print(f"{season}: boards {', '.join(names)} (trained on {train['season'].min()}-{train['season'].max()}, "
              f"{train.height} rows)", flush=True)


def mock_commands(out: Path) -> list[str]:
    cmds = [f"[product] python -m src.backtest.mock_draft --board-dir {(out / 'C0').as_posix()} --seasons {s} --reps {REPS}"
            f" --drafters sim --tag {(out / f'mock_C0_{s}').as_posix()}" for s in CUR_SEASONS]
    cmds += [f"[long] python -m src.backtest.mock_draft --board-dir {(out / v).as_posix()} --seasons {s} --reps {REPS}"
             f" --drafters sim --tag {(out / f'mock_{v}_{s}').as_posix()}" for v in VARIANTS for s in LONG_MOCK_SEASONS]
    return cmds


def boards_for(out: Path, names: list[str], seasons: list[int]) -> pl.DataFrame:
    """One row per player-season with each board's season_b side by side (players on every board)."""
    frames = []
    for s in seasons:
        base = None
        for n in names:
            b = pl.read_parquet(out / n / f"board_{s}.parquet").select("player_id", "position", "season", "actual",
                                                                       "adp", pl.col("season_b").alias(n))
            base = b if base is None else base.join(b.select("player_id", n), on="player_id", how="inner")
        frames.append(base)
    return pl.concat(frames)


def rank_diff(out: Path, a: str, b: str, seasons: list[int]) -> tuple[str, float, float, pl.DataFrame]:
    s = evaluate(boards_for(out, [a, b], seasons), [a, b])
    ci = bootstrap((s[a] - s[b]).to_numpy())
    return str(ci), ci.low, ci.high, s


def mock_diff(out: Path, a: str, b: str, seasons: list[int]) -> tuple[str, float, float, dict]:
    load = lambda v: pl.concat([pl.read_parquet(out / f"mock_{v}_{s}.parquet") for s in seasons])  # noqa: E731
    j = load(a).join(load(b), on=["season", "slot", "rep"], suffix="_b")
    d = (j["edge"] - j["edge_b"]).to_numpy()
    ci = bootstrap(d)
    by = dict(j.group_by("season").agg((pl.col("edge") - pl.col("edge_b")).mean()).sort("season").rows())
    return f"{ci} ({j.height} paired drafts)", ci.low, ci.high, by


def first_round(out: Path, name: str, seasons: list[int]) -> tuple[float, int, list[str]]:
    pts, odd, examples = [], 0, []
    for s in seasons:
        b = pl.read_parquet(out / name / f"board_{s}.parquet")
        vb, _ = vor_board(b, PRESETS["standard-ppr"])
        top = vb.sort("vor", descending=True).head(12)
        pts.append(top["actual"].mean())
        weird = top.filter(pl.col("adp").is_null() | (pl.col("adp") >= 25))
        odd += weird.height
        examples += [f"{s} {r['player_display_name']} (ADP {r['adp'] if r['adp'] is not None else '-'})"
                     for r in weird.head(3).iter_rows(named=True)]
    return float(np.mean(pts)), odd, examples


def md(rows: list[list]) -> list[str]:
    return ["| " + " | ".join(str(c) for c in r) + " |" if i != 1 else "| " + " | ".join("---" for _ in r) + " |"
            for i, r in enumerate([rows[0], rows[0], *rows[1:]])]


def score(out: Path) -> str:
    lines = [f"# Draft rankings A/B: longer history + top-of-board fixes ({date.today()})", "",
             __doc__.split("\n\n")[2], ""]
    # step 1
    m1, _, m1hi, m1by = mock_diff(out, "L0", "C0", CUR_SEASONS)
    r1, _, r1hi, _ = rank_diff(out, "L0", "C0", CUR_SEASONS)
    step1 = not m1hi < 0 and not r1hi < 0  # fails only if a CI is entirely below 0
    lines += ["## Step 1: longer history (L0 minus C0, 2022-24)", "",
              f"- mock edge: {m1}; by season " + ", ".join(f"{s} {d:+.1f}" for s, d in m1by.items()),
              f"- rank (Spearman): {r1}",
              f"- **Step 1: {'PASS - longer history replaces the current data' if step1 else 'FAIL - current data stays'}**", ""]
    # step 2
    rows, res = [["board", "mock edge vs L0 (2021-24)", "by season", "rank vs L0 (2018-24)"]], {}
    for v in ["L1", "L2", "L3"]:
        m, mlo, mhi, by = mock_diff(out, v, "L0", LONG_MOCK_SEASONS)
        r, rlo, rhi, _ = rank_diff(out, v, "L0", LONG_RANK_SEASONS)
        mean = float(np.mean(list(by.values())))
        res[v] = dict(mlo=mlo, mhi=mhi, rlo=rlo, rhi=rhi, mean=mean)
        rows.append([v, m, ", ".join(f"{s} {d:+.0f}" for s, d in by.items()), r])
    best = max(res, key=lambda v: res[v]["mean"])
    win = res[best]["mlo"] > 0 and not res[best]["rhi"] < 0
    if win:
        verdict, chosen = f"ADOPT {best} (significantly better mock drafts)", best
    else:
        chosen = next((v for v in ["L3", "L2"] if not res[v]["mhi"] < 0 and not res[v]["rhi"] < 0), "L0")
        verdict = (f"TIE - {chosen} adopted as a product choice (not significantly worse; market-consistent top)"
                   if chosen != "L0" else "REJECT - L0 stays")
    lines += ["## Step 2: fixes vs L0", "", *md(rows), "", f"- best mean mock edge: {best}",
              f"- **Step 2: {verdict}**", ""]
    # reported
    rows = [["board", "seasons", "top-12 mean actual points", "top-12 picks with ADP 25+ or none", "examples"]]
    for n, ss in [("C0", CUR_SEASONS), ("L0", CUR_SEASONS), *[(v, LONG_RANK_SEASONS) for v in VARIANTS]]:
        p, odd, ex = first_round(out, n, ss)
        rows.append([n, f"{ss[0]}-{ss[-1]}", f"{p:.0f}", odd, "; ".join(ex[:4])])
    lines += ["## Reported (no pass line): first round + sanity", "", *md(rows), "",
              f"**Result: {'LONG history' if step1 else 'CURRENT data'}; board recipe {chosen if step1 else 'see step 1'}.**"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boards", choices=["current", "long"])
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.boards == "current":
        build({"C0": {}}, CUR_SEASONS, args.out)
    elif args.boards == "long":
        build(VARIANTS, LONG_RANK_SEASONS, args.out)
        print("\n".join(["", "mock drafts:", *mock_commands(args.out)]))
    if args.score:
        text = score(args.out)
        REPORT.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
