"""Phase 0.7: Convert absolute Windows repo paths in reports/*.md to clean repo-relative paths."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def relativize_markdown(text: str) -> str:
    # Markdown file:// links pointing inside reports/
    text = re.sub(r"file:///D:/GeoSense-Fusion/reports/", "", text, flags=re.IGNORECASE)
    # Markdown file:// links pointing to other repo subdirs
    text = re.sub(r"file:///D:/GeoSense-Fusion/", "../", text, flags=re.IGNORECASE)
    # Inline Windows paths like D:\GeoSense-Fusion\... or D:/GeoSense-Fusion/...
    text = re.sub(r"D:[\\/]+GeoSense-Fusion[\\/]+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"D:[\\/]+GeoSense-Fusion\b", ".", text, flags=re.IGNORECASE)
    return text


def main() -> None:
    changed = 0
    for p in sorted(REPORTS.glob("*.md")):
        orig = p.read_text(encoding="utf-8", errors="replace")
        new = relativize_markdown(orig)
        if new != orig:
            p.write_text(new, encoding="utf-8")
            changed += 1
    print(f"Relativized paths in {changed} report markdown files.")


if __name__ == "__main__":
    main()
