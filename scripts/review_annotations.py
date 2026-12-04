"""Render COCO boxes on review sheets for semantic annotation checks."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_JSON = DATA_DIR / "annotations" / "instances.json"
OUTPUT_DIR = DATA_DIR / "review" / "annotations"
COLS, ROWS = 4, 5
TILE_W, TILE_H, CAPTION_H = 300, 220, 38


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--min-score", type=float, default=0.0, help="Only show boxes at or above this confidence")
    args = parser.parse_args()
    coco = json.loads(args.json.read_text(encoding="utf-8"))
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation.get("score", 1.0) >= args.min_score:
            annotations_by_image[annotation["image_id"]].append(annotation)

    items = []
    for image_record in coco["images"]:
        annotations = annotations_by_image.get(image_record["id"], [])
        if annotations:
            items.append((image_record, annotations))
    # Weakest predictions first so the first sheets surface likely false positives.
    items.sort(key=lambda item: min(annotation.get("score", 1.0) for annotation in item[1]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_sheet = COLS * ROWS
    for start in range(0, len(items), per_sheet):
        batch = items[start:start + per_sheet]
        canvas = Image.new("RGB", (COLS * TILE_W, ROWS * (TILE_H + CAPTION_H)), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, (record, annotations) in enumerate(batch):
            source = Image.open(DATA_DIR / record["file_name"]).convert("RGB")
            original_w, original_h = source.size
            scale = min((TILE_W - 12) / original_w, (TILE_H - 12) / original_h)
            resized = source.resize((max(1, round(original_w * scale)), max(1, round(original_h * scale))))
            col, row = offset % COLS, offset // COLS
            x, y = col * TILE_W, row * (TILE_H + CAPTION_H)
            px, py = x + (TILE_W - resized.width) // 2, y + (TILE_H - resized.height) // 2
            canvas.paste(resized, (px, py))
            for annotation in annotations:
                bx, by, bw, bh = annotation["bbox"]
                rect = (px + bx * scale, py + by * scale, px + (bx + bw) * scale, py + (by + bh) * scale)
                draw.rectangle(rect, outline=(255, 40, 40), width=3)
                score = annotation.get("score")
                if score is not None:
                    draw.text((rect[0] + 2, rect[1] + 2), f"{score:.2f}", fill=(255, 255, 0), stroke_width=1, stroke_fill=(0, 0, 0))
            min_score = min(annotation.get("score", 1.0) for annotation in annotations)
            caption = f"{start + offset + 1:03d}  {record['file_name']}  min={min_score:.2f}"
            draw.text((x + 5, y + TILE_H + 3), caption, fill="black")

        output_path = OUTPUT_DIR / f"annotation_review_{start // per_sheet + 1:02d}.jpg"
        canvas.save(output_path, quality=90)
        print(output_path)
    print(f"Reviewed {len(items)} images with {sum(len(anns) for _, anns in items)} displayed boxes.")


if __name__ == "__main__":
    main()
