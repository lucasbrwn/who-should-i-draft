"""Write README.txt (plain text, for the course hand-in) from README.md, so the two never drift apart.

    python scripts/make_readme_txt.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def plain(md: str) -> str:
    out, in_code = [], False
    for line in md.splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            out.append("    " + line)
            continue
        if re.match(r"^\|\s*-", line):  # table divider row
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            line = "  - " + cells[0] + (": " + " | ".join(cells[1:]) if len(cells) > 1 else "")
        heading = re.match(r"^(#+)\s+(.*)", line)
        if heading:
            text = heading.group(2)
            out += ["", text.upper() if len(heading.group(1)) <= 2 else text, "=" * len(text) if len(heading.group(1)) == 1
                    else "-" * len(text)]
            continue
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", line)
        line = re.sub(r"`([^`]+)`", r"\1", line)
        line = re.sub(r"^>\s?", "  ", line)
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


if __name__ == "__main__":
    (ROOT / "README.txt").write_text(plain((ROOT / "README.md").read_text(encoding="utf-8")), encoding="utf-8")
    print("wrote README.txt")
