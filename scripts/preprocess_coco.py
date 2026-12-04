"""Resize, normalize, and affine-augment COCO images while transforming boxes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_JSON = DATA_DIR / "annotations" / "instances.json"
OUTPUT_DIR = DATA_DIR / "preprocessed"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(image: np.ndarray, boxes: list[list[float]], size: int):
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + new_height, left:left + new_width] = resized
    transformed = []
    for x, y, box_width, box_height in boxes:
        x0 = max(0.0, min(float(size), x * scale + left))
        y0 = max(0.0, min(float(size), y * scale + top))
        x1 = max(0.0, min(float(size), (x + box_width) * scale + left))
        y1 = max(0.0, min(float(size), (y + box_height) * scale + top))
        transformed.append([x0, y0, x1 - x0, y1 - y0])
    return canvas, transformed


def affine(image: np.ndarray, boxes: list[list[float]], angle: float, shift: float):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    matrix[0, 2] += shift * width
    matrix[1, 2] += shift * height
    transformed_image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    transformed_boxes: list[list[float] | None] = []
    for x, y, box_width, box_height in boxes:
        corners = np.array([[x, y, 1], [x + box_width, y, 1], [x, y + box_height, 1], [x + box_width, y + box_height, 1]], dtype=np.float32)
        moved = corners @ matrix.T
        x0, y0 = np.maximum(moved.min(axis=0), [0, 0])
        x1, y1 = np.minimum(moved.max(axis=0), [width, height])
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            transformed_boxes.append([float(x0), float(y0), float(x1 - x0), float(y1 - y0)])
        else:
            transformed_boxes.append(None)
    return transformed_image, transformed_boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--angles", default="0,5,-5", help="Comma-separated rotation angles in degrees; 0 keeps the resized original")
    parser.add_argument("--shift", type=float, default=0.03, help="Fractional x/y translation for nonzero rotations")
    args = parser.parse_args()
    if args.size <= 0 or args.shift < 0:
        parser.error("--size must be positive and --shift nonnegative")
    try:
        angles = [float(value.strip()) for value in args.angles.split(",") if value.strip()]
    except ValueError:
        parser.error("--angles must be comma-separated numbers")
    if not angles:
        parser.error("At least one angle is required")

    source = json.loads(args.json.read_text(encoding="utf-8"))
    image_records = {item["id"]: item for item in source["images"]}
    annotations_by_image: dict[int, list[dict]] = {image_id: [] for image_id in image_records}
    for annotation in source["annotations"]:
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    image_out = OUTPUT_DIR / "images"
    normalized_out = OUTPUT_DIR / "normalized"
    image_out.mkdir(parents=True, exist_ok=True)
    normalized_out.mkdir(parents=True, exist_ok=True)
    out_images, out_annotations = [], []
    next_image_id = next_annotation_id = 0

    for source_id, record in image_records.items():
        source_path = DATA_DIR / record["file_name"]
        image_bgr = cv2.imread(str(source_path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"OpenCV could not read {source_path}")
        source_boxes = [annotation["bbox"] for annotation in annotations_by_image.get(source_id, [])]
        resized, resized_boxes = letterbox(image_bgr, source_boxes, args.size)

        for variant_index, angle in enumerate(angles):
            if angle == 0:
                transformed, boxes = resized.copy(), [box.copy() for box in resized_boxes]
                variant = "base"
            else:
                transformed, boxes = affine(resized, resized_boxes, angle, args.shift)
                variant = f"rot{angle:+g}_shift{args.shift:g}"

            stem = f"img_{source_id:06d}_{variant_index:02d}"
            image_name = f"{stem}.png"
            image_path = image_out / image_name
            if not cv2.imwrite(str(image_path), transformed):
                raise RuntimeError(f"Could not write {image_path}")
            rgb = cv2.cvtColor(transformed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            normalized = (rgb - MEAN) / STD
            np.save(normalized_out / f"{stem}.npy", np.transpose(normalized, (2, 0, 1)).astype(np.float32))

            next_image_id += 1
            out_images.append({
                "id": next_image_id,
                "file_name": f"images/{image_name}",
                "width": args.size,
                "height": args.size,
                "license": record.get("license", 1),
                "source_image_id": source_id,
                "augmentation": variant,
                "normalized_file": f"normalized/{stem}.npy",
            })
            # Some boxes may move fully outside the crop and be dropped. Boxes retain their image IDs.
            valid_source_annotations = annotations_by_image.get(source_id, [])
            for transformed_box, annotation in zip(boxes, valid_source_annotations):
                if transformed_box is None:
                    continue
                x, y, width, height = transformed_box
                next_annotation_id += 1
                out_annotations.append({
                    "id": next_annotation_id,
                    "image_id": next_image_id,
                    "category_id": annotation["category_id"],
                    "bbox": [round(x, 2), round(y, 2), round(width, 2), round(height, 2)],
                    "area": round(width * height, 2),
                    "segmentation": [],
                    "iscrowd": 0,
                    "score": annotation.get("score", 1.0),
                })

    output = {
        "info": {**source.get("info", {}), "description": "OpenCV letterbox resize, ImageNet normalization, and affine augmentation"},
        "licenses": source["licenses"],
        "images": out_images,
        "annotations": out_annotations,
        "categories": source["categories"],
        "normalization": {"mean_rgb": MEAN.tolist(), "std_rgb": STD.tolist(), "array_layout": "CHW", "dtype": "float32"},
    }
    output_json = OUTPUT_DIR / "instances.json"
    output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {len(out_images)} transformed images and {len(out_annotations)} boxes to {output_json}")
    print(f"Each image also has a normalized CHW float32 array under {normalized_out}.")


if __name__ == "__main__":
    main()
