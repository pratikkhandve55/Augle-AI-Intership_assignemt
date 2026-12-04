"""Create small contact sheets for a quick visual relevance review."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "images"
MANIFEST = ROOT / "data" / "sources.jsonl"
OUTPUT_DIR = ROOT / "data" / "review"
COLS, ROWS = 4, 5
TILE_W, TILE_H, CAPTION_H = 260, 190, 34


def main() -> None:
    records = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_sheet = COLS * ROWS

    for start in range(0, len(records), per_sheet):
        batch = records[start:start + per_sheet]
        canvas = Image.new("RGB", (COLS * TILE_W, ROWS * (TILE_H + CAPTION_H)), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, record in enumerate(batch):
            image_path = IMAGE_DIR / record["file_name"]
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((TILE_W - 10, TILE_H - 10))
            col, row = offset % COLS, offset // COLS
            x, y = col * TILE_W, row * (TILE_H + CAPTION_H)
            px = x + (TILE_W - image.width) // 2
            py = y + (TILE_H - image.height) // 2
            canvas.paste(image, (px, py))
            draw.text((x + 5, y + TILE_H + 3), f"{start + offset + 1:03d}  {record['file_name']}", fill="black")
        sheet_path = OUTPUT_DIR / f"contact_sheet_{start // per_sheet + 1:02d}.jpg"
        canvas.save(sheet_path, quality=88)
        print(sheet_path)

    # Backfill an openable Commons file-page link when the API omitted canonicalurl.
    updated = []
    for record in records:
        if not record.get("source_page") and record.get("image_url"):
            filename = unquote(Path(urlparse(record["image_url"]).path).name)
            record["source_page"] = "https://commons.wikimedia.org/wiki/File:" + quote(filename.replace(" ", "_"), safe="()!$&\'*+,;=:@-._~")
        updated.append(json.dumps(record, ensure_ascii=False))
    MANIFEST.write_text("\n".join(updated) + "\n", encoding="utf-8")
    print(f"Prepared {len(records)} image review entries in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
