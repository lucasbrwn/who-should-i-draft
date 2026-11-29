# Front Office

**Your league. Your data. Your advantage.**

*Course project: "Who Should I Draft?"*

An AI fantasy football draft assistant. It projects player performance from real stats, usage, and defensive matchups, then recommends the best pick for your league's settings — with the reasons behind every pick.

## Quick start

You need **Python 3.11 or newer** and **git**. Pick your computer below and follow the steps in order.
Type each command line by line into the terminal.

The virtual environment (the project's private copy of Python packages) lives in your home folder,
**not** inside the project, so OneDrive / iCloud / Dropbox don't try to sync thousands of package files.
The run scripts below expect it there.

### Windows (PowerShell)

Open **PowerShell** (Start menu, type "PowerShell"), then:

**1. One-time setup** (download the project, then install its packages)

```powershell
cd ~
git clone https://github.com/lucasbrwn/who-should-i-draft.git
cd who-should-i-draft
python -m venv $env:USERPROFILE\.venvs\whoshouldidraft
& $env:USERPROFILE\.venvs\whoshouldidraft\Scripts\python.exe -m pip install -r requirements.txt
```

Already have the project folder? Skip the `git clone` line and `cd` into your copy instead. Next time, just open PowerShell, `cd ~/who-should-i-draft`, and go to step 2.

If PowerShell says *"running scripts is disabled on this system"* in any step below, run this once and answer **Y**:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**2. Start the website**

```powershell
.\scripts\run_app.ps1
```

Open **http://127.0.0.1:5050** in your browser. Press **Ctrl+C** in PowerShell to stop it.

**3. Other commands** (optional). The first line turns the environment on for this window (the prompt then starts with `(whoshouldidraft)`); then: this week's projections, a data refresh, and all tests.

```powershell
& $env:USERPROFILE\.venvs\whoshouldidraft\Scripts\Activate.ps1
python -m src.predict --season 2026 --week 13
python -m src.ingest --seasons 2026
pytest
```

### macOS (Terminal)

Open **Terminal** (Spotlight, type "Terminal"), then:

**1. One-time setup** (download the project, then install its packages)

```bash
cd ~
git clone https://github.com/lucasbrwn/who-should-i-draft.git
cd who-should-i-draft
python3 -m venv ~/.venvs/whoshouldidraft
~/.venvs/whoshouldidraft/bin/python -m pip install -r requirements.txt
chmod +x scripts/run_app.sh
```

Next time, just open Terminal, run `cd ~/who-should-i-draft`, and go to step 2. To get the newest version later: `git pull` inside that folder.

If `python3` isn't found, install Python from https://www.python.org/downloads/ (or `brew install python`).

**2. Start the website**

```bash
./scripts/run_app.sh
```

Open **http://127.0.0.1:5050** in your browser. Press **Control+C** in Terminal to stop it. (Port 5050, not Flask's usual 5000: on macOS, AirPlay Receiver uses 5000 and answers "403 Access denied".)

**3. Other commands** (optional). The first line turns the environment on for this window (the prompt then starts with `(whoshouldidraft)`); then: this week's projections, a data refresh, and all tests.

```bash
source ~/.venvs/whoshouldidraft/bin/activate
python -m src.predict --season 2026 --week 13
python -m src.ingest --seasons 2026
pytest
```

> The automatic weekly runs (`scripts/register_*_task.ps1`) use Windows Task Scheduler and are Windows-only.
> On a Mac, run the "this week's projections" command by hand before games.

## Using the website

| Page | What it does |
|---|---|
| **Leagues** (home) | Create, edit or delete a league: teams, roster slots (including Superflex) and every scoring rule. Saved as JSON in `data/leagues/`. |
| **This week** | Every player's projection for the week **in your league's scoring**. Pick a saved league, a preset, or **Custom…** to type in rules (e.g. 0.1 pt per passing yard), and **Save as league** to keep them. Filter by QB / RB / WR / TE / FLEX / SUPERFLEX. |
| **Rankings** | This season's fantasy points leaders across all positions, tagged with position rank (WR1, RB1...), and where our preseason projection had each player. |
| **My lineup** | Pick the players on your roster; it fills your starting lineup with the best projections for your league's slots and flags close calls. |
| **Draft** | Start a draft (pick your league and slot; **Mock draft** has the other teams pick automatically), get the top 3 recommendations with reasons when you're on the clock, and see your roster and bench as you go. |

The weekly number is the **blend**: our model, ESPN and FantasyPros averaged (a third each), moved to your
scoring using our model's projected stats. In a PPR league it is the blend exactly. The page shows the newest
saved run, so run `python -m src.predict` (step 3) to get the latest week.

The site reloads itself when you save a Python or template file (refresh the browser to see changes).

## Data

With the environment turned on (step 3 above), on Windows or macOS:

```bash
python -m src.ingest
python -m src.ingest --seasons 2026
python -m src.ingest --no-download
```

Or one source at a time:

```bash
python -m src.ingest.player_stats
python -m src.ingest.schedules
python -m src.ingest.availability
python -m src.ingest.pbp
python -m src.ingest.in_game_injuries # weekly rosters + who got hurt mid-game (run after pbp)
python -m src.ingest.player_weeks
python -m src.ingest.crosscheck
python -m src.scoring.validate
```

**Player-week table:** one row per QB/RB/WR/TE per regular-season game where he took an offensive snap or recorded a stat. Zero = played and did nothing; no row = didn't play. Includes snap share, that week's injury report, and `left_injured` (hurt mid-game and played under half his usual snaps).

**Line snapshots:** Vegas lines for upcoming games are appended to `data/raw/schedules/line_snapshots.parquet` with a timestamp (only when a line changes). On Windows, `scripts/register_snapshot_task.ps1` schedules this daily at 9 AM plus before the Thursday/Sunday/Monday game slots; output goes to `logs/line_snapshots.log`.

## Executable (no Python needed)

`FrontOffice-windows.zip`: unzip it anywhere, open the `FrontOffice` folder and double-click
**FrontOffice.exe**. A window opens and your browser goes to http://127.0.0.1:5050; close the window to
stop it. It includes the 2026 draft board and the newest weekly projections at the time it was built.

To build it yourself (environment on, from the project folder; build on the OS you want it to run on):

```bash
python -m pip install pyinstaller
python scripts/build_exe.py      # output: ~/FrontOffice-build/dist/ (folder + zip)
```

## Rebuild everything from scratch

A fresh clone already has what the website needs (the 2026 draft board and saved weekly runs), so this is
optional. To regenerate all data and the draft board yourself (environment on, from the project folder; the
downloads take a while):

```bash
python -m src.ingest              # download every raw source, 2015 through this season
python -m src.ingest.consensus    # FantasyPros rankings + ADP matching
python -m src.ingest.win_totals   # preseason win totals
python -m src.features            # build the model inputs
python -m src.models.season       # season projections + the draft boards (prints the 2026 top 10)
```

A rebuild downloads the newest data, and nflverse sometimes revises past seasons (in November 2026 it
updated the play-by-play EPA values for 2020+), so rebuilt projections can differ a little from the committed
board (checked 2026-11-29 from a fresh clone: about 4 points per player on average). The website and the
reports use the committed files. If the weather download says the service is busy, it waits and retries.

## Checking the results

```bash
pytest                                                   # all automated tests
python -m src.backtest.grade_week --season 2026 --week 12  # grade a finished week vs ESPN / FantasyPros
python -m src.backtest.mock_draft --help                   # mock-draft backtest options
```

Results reports are in `docs/reports/` (the 2025 holdout exam: `final_exam_2025_weekly.md` and
`final_exam_2025_draft.md`). The test procedure is `WhoShouldIDraft - Test Procedure.docx`.

## Layout

| Path | Module |
|---|---|
| `src/ingest/` | M1 — data ingestion (nflverse, 2015+; the weekly model trains on 2020+) |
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
