"""Entry point of the Front Office executable (SCRUM-82): start the website and open it in the browser.

Built by scripts/build_exe.py. Also runs as a plain script: python scripts/frontoffice_app.py
Inside the executable the project files sit next to it (PyInstaller's _internal folder), so the working
folder is moved there: the app's relative paths (data/, predictions/) then resolve the same way as in the repo.
"""

import os
import sys
import threading
import webbrowser
from pathlib import Path

PORT = 5050
URL = f"http://127.0.0.1:{PORT}"

if getattr(sys, "frozen", False):
    ROOT = Path(sys._MEIPASS)  # noqa: SLF001 (PyInstaller's bundle folder)
else:
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app import create_app  # noqa: E402  (after the folder move)


def main() -> None:
    print("Front Office is starting...")
    print(f"Open {URL} if your browser doesn't open by itself.")
    print("Close this window (or press Ctrl+C) to stop it.")
    threading.Timer(1.5, lambda: webbrowser.open(URL)).start()
    create_app().run(host="127.0.0.1", port=PORT, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
