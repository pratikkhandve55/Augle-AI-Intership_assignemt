"""Validate the generated COCO bbox JSON and check referenced image files."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "data" / "annotations" / "instances.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file", nargs="?", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()
    data = json.loads(args.json_file.read_text(encoding="utf-8"))
    dataset_root = args.json_file.parent
    if not (dataset_root / "images").is_dir() and (dataset_root.parent / "images").is_dir():
        dataset_root = dataset_root.parent
    errors: list[str] = []

    for key in ("info", "licenses", "images", "annotations", "categories"):
        if key not in data:
            errors.append(f"Missing top-level COCO key: {key}")
    if errors:
        raise SystemExit("\n".join(errors))

    image_by_id = {image.get("id"): image for image in data["images"]}
    category_ids = {category.get("id") for category in data["categories"]}
    license_ids = {license_item.get("id") for license_item in data["licenses"]}
    if len(image_by_id) != len(data["images"]):
        errors.append("Image IDs are not unique")
    if len(category_ids) != len(data["categories"]):
        errors.append("Category IDs are not unique")
    annotation_ids = [annotation.get("id") for annotation in data["annotations"]]
    if len(set(annotation_ids)) != len(annotation_ids):
        errors.append("Annotation IDs are not unique")

    for image in data["images"]:
        path = dataset_root / image.get("file_name", "")
        if not path.is_file():
            errors.append(f"Image {image.get('id')} file missing: {path}")
            continue
        try:
            with Image.open(path) as source:
                actual_width, actual_height = source.size
            if (actual_width, actual_height) != (image.get("width"), image.get("height")):
                errors.append(f"Image {image.get('id')} dimensions mismatch: JSON {(image.get('width'), image.get('height'))}, file {(actual_width, actual_height)}")
        except Exception as exc:
            errors.append(f"Image {image.get('id')} cannot be opened: {exc}")
        if image.get("license") not in license_ids:
            errors.append(f"Image {image.get('id')} references missing license {image.get('license')}")

    for annotation in data["annotations"]:
        image = image_by_id.get(annotation.get("image_id"))
        if image is None:
            errors.append(f"Annotation {annotation.get('id')} references missing image {annotation.get('image_id')}")
            continue
        if annotation.get("category_id") not in category_ids:
            errors.append(f"Annotation {annotation.get('id')} references missing category")
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in bbox):
            errors.append(f"Annotation {annotation.get('id')} has an invalid bbox")
            continue
        x, y, width, height = bbox
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image["width"] + 1e-3 or y + height > image["height"] + 1e-3:
            errors.append(f"Annotation {annotation.get('id')} bbox is out of image bounds: {bbox}")
        if not math.isclose(annotation.get("area", -1), width * height, rel_tol=1e-3, abs_tol=1e-2):
            errors.append(f"Annotation {annotation.get('id')} area does not match bbox area")
        if not isinstance(annotation.get("segmentation"), list):
            errors.append(f"Annotation {annotation.get('id')} segmentation must be a list (empty for bbox-only)")

    print(f"Images: {len(data['images'])}; annotations: {len(data['annotations'])}; categories: {len(data['categories'])}")
    if errors:
        print(f"Validation failed with {len(errors)} issue(s):")
        for error in errors[:100]:
            print(f"- {error}")
        raise SystemExit(1)
    print("COCO structure and image references are valid.")


if __name__ == "__main__":
    main()
