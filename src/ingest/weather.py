"""Game weather from Open-Meteo (SCRUM-44): fills nflverse's gaps and gives forecasts for upcoming games.

Why: nflverse records weather after the game, and it is missing for 49% of 2022 outdoor games, 21% of
2023 and most of 2026 (checked 2026-11-27). Live predictions got no weather at all. Open-Meteo has a free
historical archive (ERA5 reanalysis, hourly) and a free 16-day forecast, looked up by stadium location
(data/reference/stadiums.csv).

Per game: average temperature (F) and wind speed (mph) over kickoff..kickoff+3h, and total precipitation
(inches) over the same window. Kickoff = nflverse gameday + gametime (US Eastern).
    archive   finished games (the archive lags a few days)
    forecast  the last 7 days + the next 16 (for games the archive doesn't have yet)
Saved to data/raw/weather/open_meteo_games.parquet (game_id, om_temp, om_wind, om_precip, om_source).

Open-Meteo's free API is for non-commercial use (a paid plan is needed for a commercial product).

    python -m src.ingest.weather                 # every season in the schedules
    python -m src.ingest.weather --seasons 2026  # just this season (also run by python -m src.ingest)
    python -m src.ingest.weather --validate      # compare with nflverse where both exist
"""

import argparse
import json
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import certifi
import polars as pl

from src.features.team import read_schedules

STADIUMS = Path("data/reference/stadiums.csv")
OUT = Path("data/raw/weather/open_meteo_games.parquet")
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,wind_speed_10m,precipitation"
UNITS = {"temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch", "timezone": "GMT"}
EASTERN = ZoneInfo("America/New_York")
WINDOW_HOURS = 3
# verify TLS against certifi's current CA bundle (this Python's default store rejects Open-Meteo's chain)
TLS = ssl.create_default_context(cafile=certifi.where())


def _get(url: str, params: dict) -> dict:
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": "whoshouldidraft-weather/1.0"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60, context=TLS) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001  (rate limit / transient: back off and retry)
            if attempt == 5:
                raise
            # 429 = Open-Meteo's per-minute/hour limit (a full 2015+ rebuild is close to it): wait it out
            wait = 5 * (attempt + 1)
            if getattr(e, "code", None) == 429:
                retry_after = (getattr(e, "headers", None) or {}).get("Retry-After")
                wait = int(retry_after) if str(retry_after or "").isdigit() else 60 * (attempt + 1)
                print(f"  weather service busy (429): waiting {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def hourly_frame(payload: dict) -> pl.DataFrame:
    h = payload["hourly"]
    return pl.DataFrame({"time": h["time"], "temp": h["temperature_2m"], "wind": h["wind_speed_10m"],
                         "precip": h["precipitation"]}).with_columns(
        time=pl.col("time").str.strptime(pl.Datetime("us", "UTC"), "%Y-%m-%dT%H:%M"))


def kickoff_utc(gameday: str, gametime: str | None) -> datetime:
    local = datetime.strptime(f"{gameday} {gametime or '13:00'}", "%Y-%m-%d %H:%M").replace(tzinfo=EASTERN)
    return local.astimezone(timezone.utc)


def game_weather(hours: pl.DataFrame, kick: datetime) -> tuple[float | None, float | None, float | None]:
    start = kick.replace(minute=0, second=0, microsecond=0)
    w = hours.filter((pl.col("time") >= start) & (pl.col("time") < start + timedelta(hours=WINDOW_HOURS)))
    if w.is_empty() or w["temp"].null_count() == w.height:
        return None, None, None
    return float(w["temp"].mean()), float(w["wind"].mean()), float(w["precip"].sum())


def fetch(schedules: pl.DataFrame, today: date | None = None) -> pl.DataFrame:
    today = today or date.today()
    stadiums = pl.read_csv(STADIUMS)
    games = schedules.select("game_id", "stadium_id", "gameday", "gametime").drop_nulls(["stadium_id", "gameday"])
    missing = set(games["stadium_id"]) - set(stadiums["stadium_id"])
    if missing:
        raise SystemExit(f"stadiums without coordinates (add to {STADIUMS}): {sorted(missing)}")
    rows = []
    archive_end = today - timedelta(days=6)
    for sid, lat, lon in stadiums.select("stadium_id", "lat", "lon").rows():
        g = games.filter(pl.col("stadium_id") == sid)
        if g.is_empty():
            continue
        days = sorted(g["gameday"].unique().to_list())
        first, last = days[0], days[-1]
        hours = []
        if date.fromisoformat(first) <= archive_end:
            hours.append(hourly_frame(_get(ARCHIVE, {"latitude": lat, "longitude": lon, "start_date": first,
                                                      "end_date": min(date.fromisoformat(last), archive_end).isoformat(),
                                                      "hourly": HOURLY, **UNITS})).with_columns(src=pl.lit("archive")))
        if date.fromisoformat(last) > archive_end:
            hours.append(hourly_frame(_get(FORECAST, {"latitude": lat, "longitude": lon, "past_days": 7,
                                                       "forecast_days": 16, "hourly": HOURLY, **UNITS}))
                         .with_columns(src=pl.lit("forecast")))
        hours = pl.concat(hours).unique("time", keep="first").sort("time")  # archive wins where both exist
        for game_id, gameday, gametime in g.select("game_id", "gameday", "gametime").rows():
            kick = kickoff_utc(gameday, gametime)
            t, w, p = game_weather(hours, kick)
            src = hours.filter(pl.col("time") >= kick.replace(minute=0, second=0, microsecond=0))["src"].head(1).to_list()
            rows.append((game_id, t, w, p, src[0] if src and t is not None else None))
        print(f"  {sid}: {g.height} games", flush=True)
        time.sleep(0.5)
    return pl.DataFrame(rows, schema=["game_id", "om_temp", "om_wind", "om_precip", "om_source"], orient="row")


def ingest(seasons: list[int]) -> None:
    """Refresh these seasons' games (archive for finished games, forecast for upcoming) and merge them into
    the saved file. Run by python -m src.ingest, so every weekly run gets fresh forecasts."""
    fresh = fetch(read_schedules().filter(pl.col("season").is_in(seasons)))
    if OUT.exists():
        fresh = pl.concat([read_weather().join(fresh.select("game_id"), on="game_id", how="anti"), fresh])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh.write_parquet(OUT)
    print(f"Saved {fresh.height} games to {OUT}; missing: {fresh['om_temp'].null_count()} (games beyond the 16-day forecast)")


def read_weather() -> pl.DataFrame:
    return pl.read_parquet(OUT)


def validate() -> str:
    s = read_schedules().filter(pl.col("roof").is_in(["outdoors", "open"])).select("game_id", "season", "temp", "wind")
    j = s.join(read_weather(), on="game_id").drop_nulls(["temp", "wind", "om_temp", "om_wind"])
    c = j.select(pl.corr("temp", "om_temp").alias("temp_r"), pl.corr("wind", "om_wind").alias("wind_r"),
                 (pl.col("om_temp") - pl.col("temp")).mean().alias("temp_bias"),
                 (pl.col("om_temp") - pl.col("temp")).abs().mean().alias("temp_mae"),
                 (pl.col("om_wind") - pl.col("wind")).mean().alias("wind_bias"),
                 (pl.col("om_wind") - pl.col("wind")).abs().mean().alias("wind_mae")).row(0, named=True)
    return (f"{j.height} outdoor games with both: temp r={c['temp_r']:.3f} (Open-Meteo minus nflverse: bias "
            f"{c['temp_bias']:+.1f} F, MAE {c['temp_mae']:.1f} F); wind r={c['wind_r']:.3f} (bias {c['wind_bias']:+.1f} mph, "
            f"MAE {c['wind_mae']:.1f} mph)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--seasons", type=int, nargs="+", default=None, help="refresh only these seasons (default: all)")
    args = ap.parse_args()
    if args.validate:
        print(validate())
        return
    ingest(args.seasons or sorted(read_schedules()["season"].unique().to_list()))


if __name__ == "__main__":
    main()
