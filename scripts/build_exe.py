"""Build the Front Office executable (SCRUM-82) with PyInstaller.

    python -m pip install pyinstaller
    python scripts/build_exe.py

Output (outside the project, so OneDrive/iCloud don't sync hundreds of MB): ~/FrontOffice-build/dist/FrontOffice/
(FrontOffice.exe on Windows, FrontOffice on macOS) plus ~/FrontOffice-build/dist/FrontOffice-<os>.zip to hand in. It runs on a computer without Python. Build on the same OS the grader uses: a Windows build
does not run on a Mac and vice versa.

Bundled: the website, the 2026 draft board, the newest saved weekly run (and this season's stats for the
Rankings page), the Vegas lines strip data and your saved leagues. Not bundled: the raw data and model
training (the executable shows the projections; it does not rebuild them).
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "FrontOffice"
BUILD = Path.home() / "FrontOffice-build"
SEP = ";" if sys.platform == "win32" else ":"
NEEDS = ("blend.csv", "all_players.csv", "stats.csv", "games.csv")


def newest_run() -> Path:
    runs = [d for d in (ROOT / "predictions").glob("*_wk*_*") if all((d / f).exists() for f in NEEDS)]
    if not runs:
        raise SystemExit("No complete prediction run in predictions/: run python -m src.predict first.")
    return max(runs, key=lambda d: d.name.split("_")[-1])


def main() -> None:
    run = newest_run()
    data = [
        ("app/templates", "app/templates"),
        ("app/static", "app/static"),
        ("data/processed/season_projections/board_2026.parquet", "data/processed/season_projections"),
        ("data/raw/schedules/line_snapshots.parquet", "data/raw/schedules"),
        ("data/raw/schedules/schedules_2026.parquet", "data/raw/schedules"),
        ("data/leagues", "data/leagues"),
        (str(run.relative_to(ROOT)), str(run.relative_to(ROOT))),
    ]
    missing = [src for src, _ in data if not (ROOT / src).exists()]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--name", NAME,
           "--distpath", str(BUILD / "dist"), "--workpath", str(BUILD / "work"), "--specpath", str(BUILD / "work"),
           "--paths", str(ROOT), "--collect-submodules", "app",
           *[a for src, dst in data for a in ("--add-data", f"{ROOT / src}{SEP}{dst}")],
           str(ROOT / "scripts" / "frontoffice_app.py")]
    print(f"Bundling weekly run {run.name}")
    subprocess.run(cmd, check=True, cwd=ROOT)
    out = BUILD / "dist" / NAME
    (out / "_internal" / "data" / "drafts").mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(
        "Front Office (Who Should I Draft?)\n\n"
        f"Double-click {NAME}{'.exe' if sys.platform == 'win32' else ''}. A window opens and your browser goes to\n"
        "http://127.0.0.1:5050 . Close the window to stop it. No Python needed.\n"
        f"Projections included: {run.name} (weekly) and the 2026 draft board.\n", encoding="utf-8")
    zip_base = BUILD / "dist" / f"{NAME}-{'windows' if sys.platform == 'win32' else 'mac'}"
    shutil.make_archive(str(zip_base), "zip", BUILD / "dist", NAME)
    print(f"Done: {out}  and  {zip_base}.zip")


if __name__ == "__main__":
    main()
