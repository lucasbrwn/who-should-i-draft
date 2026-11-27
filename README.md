# Front Office

**Your league. Your data. Your advantage.**

*Course project: "Who Should I Draft?"*

An AI fantasy football draft assistant. It projects player performance from real stats, usage, and defensive matchups, then recommends the best pick for your league's settings — with the reasons behind every pick.

## Quick start

You need **Python 3.11 or newer** and **git**. Pick your computer below and follow the steps in order.
Every command is typed in a terminal, from the project folder (the folder with this README in it).

The virtual environment (the project's private copy of Python packages) lives in your home folder,
**not** inside the project, so OneDrive / iCloud / Dropbox don't try to sync thousands of package files.
The run scripts below expect it there.

### Windows (PowerShell)

Open **PowerShell** (Start menu, type "PowerShell"), then:

**1. One-time setup**

```powershell
cd path\to\who-should-i-draft                       # the project folder
python -m venv $env:USERPROFILE\.venvs\whoshouldidraft
& $env:USERPROFILE\.venvs\whoshouldidraft\Scripts\python.exe -m pip install -r requirements.txt
```

If PowerShell says *"running scripts is disabled on this system"* in any step below, run this once and answer **Y**:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**2. Start the website**

```powershell
.\scripts\run_app.ps1
```

Open **http://127.0.0.1:5000** in your browser. Press **Ctrl+C** in PowerShell to stop it.

**3. Other commands** (optional): first turn the environment on for this PowerShell window, then use `python`:

```powershell
& $env:USERPROFILE\.venvs\whoshouldidraft\Scripts\Activate.ps1    # prompt now starts with (whoshouldidraft)
python -m src.predict --season 2026 --week 13                          # this week's projections
python -m src.ingest --seasons 2026                                     # refresh this season's data
pytest                                                                  # run all tests
```

### macOS (Terminal)

Open **Terminal** (Spotlight, type "Terminal"), then:

**1. One-time setup**

```bash
cd path/to/who-should-i-draft                         # the project folder
python3 -m venv ~/.venvs/whoshouldidraft
~/.venvs/whoshouldidraft/bin/python -m pip install -r requirements.txt
chmod +x scripts/run_app.sh
```

If `python3` isn't found, install Python from https://www.python.org/downloads/ (or `brew install python`).

**2. Start the website**

```bash
./scripts/run_app.sh
```

Open **http://127.0.0.1:5000** in your browser. Press **Control+C** in Terminal to stop it.

**3. Other commands** (optional): first turn the environment on for this Terminal window, then use `python`:

```bash
source ~/.venvs/whoshouldidraft/bin/activate        # prompt now starts with (whoshouldidraft)
python -m src.predict --season 2026 --week 13       # this week's projections
python -m src.ingest --seasons 2026                 # refresh this season's data
pytest                                              # run all tests
```

> The automatic weekly runs (`scripts/register_*_task.ps1`) use Windows Task Scheduler and are Windows-only.
> On a Mac, run the "this week's projections" command by hand before games.

## Using the website

| Page | What it does |
|---|---|
| **Leagues** (home) | Create, edit or delete a league: teams, roster slots (including Superflex) and every scoring rule. Saved as JSON in `data/leagues/`. |
| **This week** | Every player's projection for the week **in your league's scoring**. Pick a saved league, a preset, or **Custom…** to type in rules (e.g. 0.1 pt per passing yard), and **Save as league** to keep them. Filter by QB / RB / WR / TE / FLEX / SUPERFLEX. |

The weekly number is the **blend**: our model, ESPN and FantasyPros averaged (a third each), moved to your
scoring using our model's projected stats. In a PPR league it is the blend exactly. The page shows the newest
saved run, so run `python -m src.predict` (step 3) to get the latest week.

The site reloads itself when you save a Python or template file (refresh the browser to see changes).

## Data

With the environment turned on (step 3 above), on Windows or macOS:

```bash
python -m src.ingest                  # everything below, then data/processed/player_weeks.parquet
python -m src.ingest --seasons 2026   # weekly refresh of the current season
python -m src.ingest --no-download    # rebuild processed tables from raw files on disk
```

Or one source at a time:

```bash
python -m src.ingest.player_stats     # weekly player stats, 2020+
python -m src.ingest.schedules        # schedules, Vegas lines, weather + line snapshot
python -m src.ingest.availability     # snap counts + injury reports (run after player_stats)
python -m src.ingest.pbp              # play-by-play + participation + FTN charting
python -m src.ingest.in_game_injuries # weekly rosters + who got hurt mid-game (run after pbp)
python -m src.ingest.player_weeks     # the master table (run last)
python -m src.ingest.crosscheck       # verify stats against play-by-play
python -m src.scoring.validate        # verify the scoring engine against nflverse + Sleeper
```

**Player-week table:** one row per QB/RB/WR/TE per regular-season game where he took an offensive snap or recorded a stat. Zero = played and did nothing; no row = didn't play. Includes snap share, that week's injury report, and `left_injured` (hurt mid-game and played under half his usual snaps).

**Line snapshots:** Vegas lines for upcoming games are appended to `data/raw/schedules/line_snapshots.parquet` with a timestamp (only when a line changes). On Windows, `scripts/register_snapshot_task.ps1` schedules this daily at 9 AM plus before the Thursday/Sunday/Monday game slots; output goes to `logs/line_snapshots.log`.

## Layout

| Path | Module |
|---|---|
| `src/ingest/` | M1 — data ingestion (nflverse, 2020+) |
| `src/scoring/` | M2 — league config + scoring engine |
| `src/features/` | M3 — feature engineering |
| `src/models/` | M4 — projection models |
| `src/backtest/` | M5 — backtest and validation |
| `src/draft/` | M6 — draft recommender |
| `app/` | M7 — Flask frontend |
| `notebooks/` | Research and exploration (M1.5) |
| `data/raw/`, `data/processed/` | Generated data (not committed) |
| `tests/` | pytest suite |

Planning and tasks are tracked in Jira (project SCRUM).
