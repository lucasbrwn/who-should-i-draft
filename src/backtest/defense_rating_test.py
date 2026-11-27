"""Defense rating A/B (SCRUM-89, 2026-11-27): does a blended, opponent-adjusted defense rating help?

Lucas: "defense really does matter." On 2026-11-14 the raw opponent windows scored ~zero importance, while
hindsight tiers showed a real ~2.7 (QB) / 3.2 (RB) point swing. src/features/defense_rating.py builds the
pre-game rating that should capture it (opponent-adjusted, last season blended in; K=4, REGRESS=0.5 fixed).

Rules (LOCKED 2026-11-27 before any result was computed; Lucas: "Sounds good"):
    base        the weekly model as decided by the weather A/B the same day (docs/reports/weather_test_*.md):
                Open-Meteo weather if that verdict is KEEP, nflverse weather otherwise. Both versions below
                use the same base, so this test measures the defense rating alone.
    champion    base without opp_def_rating
    challenger  base with opp_def_rating
    data        walk-forward harness, 2021-2024, standard PPR (2025 is "seen")
    KEEP the defense rating only if BOTH:
      1. at least one position's paired MAE difference (challenger - champion) has a 95% CI entirely below 0
      2. no position's CI is entirely above 0
    Otherwise (including any tie) it is not used.
    Reported, no pass line: MAE against the most extreme defenses (opponent rating in the top / bottom 20%
    for that position), where a defense effect should show most.

    python -m src.backtest.defense_rating_test     (rebuild features first: python -m src.features)
"""

from datetime import date
from pathlib import Path

import polars as pl

from src.backtest.harness import compare, run, summarize, weekly_metrics
from src.features.defense_rating import FEATURES
from src.features.team import WX_FEATURES
from src.models.boosting import TUNED_PATH, BoostingModel

FEATURES_PATH = Path("data/processed/features.parquet")
REPORT = Path(f"docs/reports/defense_rating_test_{date.today()}.md")
CHAMPION, CHALLENGER = "no_def_rating", "with_def_rating"


def weather_base() -> tuple[list[str], str]:
    reports = sorted(Path("docs/reports").glob("weather_test_*.md"))
    if not reports:
        raise SystemExit("run the weather A/B first (python -m src.backtest.weather_test)")
    keep = "**Verdict: KEEP" in reports[-1].read_text(encoding="utf-8")
    return (["temp", "wind"], "Open-Meteo weather") if keep else (WX_FEATURES, "nflverse weather")


def markdown(df: pl.DataFrame) -> str:
    rows = [df.columns, ["---"] * df.width] + [[str(v) for v in r] for r in df.rows()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def main() -> None:
    feats = pl.read_parquet(FEATURES_PATH)
    assert all(c in feats.columns for c in FEATURES), "rebuild features first: python -m src.features"
    base_drop, base_name = weather_base()
    champ = BoostingModel(tuned=TUNED_PATH, name=CHAMPION, drop=base_drop + FEATURES)
    chall = BoostingModel(tuned=TUNED_PATH, name=CHALLENGER, drop=base_drop)
    cache = Path("data/processed/ab_defense_rating_results.parquet")
    if cache.exists():
        results = pl.read_parquet(cache)
    else:
        results = pl.concat([run(champ, feats), run(chall, feats)])
        results.write_parquet(cache)
    weekly = weekly_metrics(results)
    diff = compare(weekly, CHALLENGER, CHAMPION)

    sig_better = sig_worse = 0
    for lo, hi in diff.select(pl.col("mae_diff").str.extract(r"\[(-?[\d.]+),").cast(pl.Float64).alias("lo"),
                              pl.col("mae_diff").str.extract(r", (-?[\d.]+)\]").cast(pl.Float64).alias("hi")).rows():
        sig_better += hi < 0
        sig_worse += lo > 0
    keep = sig_better >= 1 and sig_worse == 0

    r = feats.select("player_id", "season", "week", "position", "opp_def_rating").drop_nulls()
    cut = r.group_by("position").agg(lo=pl.col("opp_def_rating").quantile(0.2), hi=pl.col("opp_def_rating").quantile(0.8))
    extreme = r.join(cut, on="position").filter((pl.col("opp_def_rating") <= pl.col("lo")) | (pl.col("opp_def_rating") >= pl.col("hi")))
    ext = results.join(extreme.select("player_id", "season", "week"), on=["player_id", "season", "week"], how="semi")
    ext_mae = (ext.group_by("model", "position").agg(n=pl.len(), mae=(pl.col("pred") - pl.col("actual")).abs().mean().round(3))
               .sort("position", "model"))

    text = "\n".join([
        f"# Defense rating A/B ({date.today()})", "", __doc__.split("\n\n")[2], "", f"Base used: **{base_name}**.", "",
        markdown(summarize(weekly)), "",
        f"## {CHALLENGER} minus {CHAMPION} (paired over weeks; MAE: negative = better)", "", markdown(diff), "",
        "## Games against the most extreme defenses (top / bottom 20% rating; reported, no pass line)", "", markdown(ext_mae), "",
        f"- Rule 1 (a position significantly better): {'PASS' if sig_better else 'FAIL'} ({sig_better} position(s))",
        f"- Rule 2 (no position significantly worse): {'PASS' if not sig_worse else 'FAIL'} ({sig_worse} position(s))",
        f"- **Verdict: {'KEEP the defense rating' if keep else 'REJECT - not used'}**"]) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
