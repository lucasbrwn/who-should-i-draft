"""Weather A/B (SCRUM-44, 2026-11-27): does complete weather data change the weekly model?

Why: on 2026-11-14 weather showed ~zero importance, but nflverse weather was missing for 49% of 2022
outdoor games and 21% of 2023, and live predictions got none. Lucas: "weather really does matter, we should
see if that will change anything." src/ingest/weather.py now fills every past game (Open-Meteo archive at
kickoff; vs nflverse where both exist: temp r=0.977, wind r=0.684) and gives forecasts for upcoming games.

Rules (LOCKED 2026-11-27 before any result was computed; Lucas: "Sounds good"):
    champion    boosting with nflverse temp / wind (gaps stay missing), no precipitation  (drops wx_*)
    challenger  boosting with Open-Meteo wx_temp / wx_wind / wx_precip  (drops nflverse temp / wind)
    data        same walk-forward harness as every feature test (src/backtest/harness.py, 2021-2024,
                standard PPR; 2025 is "seen"), same tuned settings, same everything else.
    KEEP the challenger only if BOTH:
      1. at least one position's paired MAE difference (challenger - champion) has a 95% CI entirely
         below 0, and
      2. no position's CI is entirely above 0.
    Otherwise (including any tie) the model keeps nflverse weather.
    Reported, no pass line: the same comparison on bad-weather games only (outdoors with Open-Meteo wind
    >= 15 mph, or precipitation >= 0.1 in, or temperature <= 32 F), since that's where weather should show.

    python -m src.backtest.weather_test        (rebuild features first: python -m src.features)
"""

from datetime import date
from pathlib import Path

import polars as pl

from src.backtest.harness import compare, run, summarize, weekly_metrics
from src.features.defense_rating import FEATURES as DEF_RATING
from src.features.team import WX_FEATURES
from src.models.boosting import TUNED_PATH, BoostingModel

FEATURES_PATH = Path("data/processed/features.parquet")
REPORT = Path(f"docs/reports/weather_test_{date.today()}.md")
CHAMPION, CHALLENGER = "nflverse_weather", "open_meteo_weather"
BAD = (pl.col("wx_wind") >= 15) | (pl.col("wx_precip") >= 0.1) | (pl.col("wx_temp") <= 32)


def markdown(df: pl.DataFrame) -> str:
    rows = [df.columns, ["---"] * df.width] + [[str(v) for v in r] for r in df.rows()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def main() -> None:
    feats = pl.read_parquet(FEATURES_PATH)
    assert all(c in feats.columns for c in WX_FEATURES), "rebuild features first: python -m src.features"
    champ = BoostingModel(tuned=TUNED_PATH, name=CHAMPION, drop=WX_FEATURES + DEF_RATING)  # current product: no defense rating
    chall = BoostingModel(tuned=TUNED_PATH, name=CHALLENGER, drop=["temp", "wind"] + DEF_RATING)
    cache = Path("data/processed/ab_weather_results.parquet")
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

    bad_ids = feats.filter(BAD & ~pl.col("is_dome").fill_null(False)).select("player_id", "season", "week")
    bad = results.join(bad_ids, on=["player_id", "season", "week"], how="semi")
    bad_mae = (bad.group_by("model", "position").agg(n=pl.len(), mae=(pl.col("pred") - pl.col("actual")).abs().mean().round(3))
               .sort("position", "model"))

    text = "\n".join([
        f"# Weather A/B: Open-Meteo vs nflverse weather ({date.today()})", "", __doc__.split("\n\n")[2], "",
        markdown(summarize(weekly)), "",
        f"## {CHALLENGER} minus {CHAMPION} (paired over weeks; MAE: negative = better)", "", markdown(diff), "",
        "## Bad-weather games only (reported, no pass line)", "", markdown(bad_mae), "",
        f"- Rule 1 (a position significantly better): {'PASS' if sig_better else 'FAIL'} ({sig_better} position(s))",
        f"- Rule 2 (no position significantly worse): {'PASS' if not sig_worse else 'FAIL'} ({sig_worse} position(s))",
        f"- **Verdict: {'KEEP Open-Meteo weather' if keep else 'REJECT - nflverse weather stays'}**"]) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
