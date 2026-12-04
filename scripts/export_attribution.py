"""Write a human-readable image attribution table from the source manifest."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "sources.jsonl"
OUTPUT = ROOT / "ATTRIBUTION.md"


def markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def main() -> None:
    records = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = [
        "# Image attribution",
        "",
        "The image files in `data/images/` were collected from Wikimedia Commons. Each image keeps its own license and creator credit; this list does not replace the license terms on the linked source page. The project code and annotations are separate from these image licenses.",
        "",
        "| File | Creator / credit | License | Wikimedia source page |",
        "| --- | --- | --- | --- |",
    ]
    for record in sorted(records, key=lambda item: item.get("file_name", "")):
        artist = html.unescape(re.sub(r"<[^>]*>", "", record.get("artist", "Unknown"))).strip() or "Unknown"
        file_name = markdown_cell(record.get("file_name", "Unknown"))
        license_name = markdown_cell(record.get("license", "Check source page"))
        source = record.get("source_page", "")
        source_link = f"[Wikimedia Commons]({source})" if source else "Source page missing"
        lines.append(f"| `{file_name}` | {markdown_cell(artist)} | {license_name} | {source_link} |")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote attribution for {len(records)} images to {OUTPUT}")


if __name__ == "__main__":
    main()
