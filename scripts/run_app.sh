#!/usr/bin/env bash
# Start the web app in debug mode (auto-restarts when you save a file). macOS / Linux.
#   ./scripts/run_app.sh          (from the project folder)
# Then open http://127.0.0.1:5050 and press Ctrl+C here to stop.

repo="$(cd "$(dirname "$0")/.." && pwd)"
python="$HOME/.venvs/whoshouldidraft/bin/python"

if [ ! -x "$python" ]; then
  echo "Project environment not found at $python. See README > Setup (macOS)." >&2
  exit 1
fi

cd "$repo" && exec "$python" -m flask --app app run --debug --port 5050
