"""Generate draft COCO bounding-box annotations with zero-shot Grounding DINO."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "images"
MANIFEST = ROOT / "data" / "sources.jsonl"
OUTPUT = ROOT / "data" / "annotations" / "instances.json"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
PROMPT = (
    "industrial robotic arm. robotic manipulator. robot arm. "
    "car. cougar. cat. helicopter. airplane. tank. weapon. shoe. person. landscape."
)
TARGET_LABEL_TERMS = ("robotic arm", "robot arm", "robotic manipulator")
CLIP_CLASSES = [
    ("industrial", "a photo of an industrial robotic arm working in a factory"),
    ("industrial", "a photo of a robotic manipulator in an industrial setting"),
    ("industrial", "a photo of a manufacturing robot arm on a production line"),
    ("cougar", "a photo of a cougar or mountain lion animal"),
    ("animal", "a photo of a wild animal"),
    ("car", "a photo of a passenger car or rally car"),
    ("military vehicle", "a photo of a tank or military vehicle"),
    ("aircraft", "a photo of a helicopter or airplane"),
    ("weapon", "a photo of a weapon, ammunition, or military equipment"),
    ("sports item", "a photo of sports shoes or sports clothing"),
    ("person", "a photo of a person playing a sport"),
    ("other robot", "a photo of a quadruped robot or humanoid robot"),
    ("other", "a photo of an unrelated object, sculpture, or landscape"),
]
CLIP_POSITIVE_COUNT = 3


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def box_iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def suppress_duplicates(detections: list[dict], iou_threshold: float = 0.65) -> list[dict]:
    kept: list[dict] = []
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        if all(box_iou(detection["bbox"], prior["bbox"]) < iou_threshold for prior in kept):
            kept.append(detection)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.30, help="Minimum Grounding DINO box score")
    parser.add_argument("--clip-threshold", type=float, default=0.45, help="Minimum CLIP probability mass for industrial-arm prompts")
    parser.add_argument("--no-clip", action="store_true", help="Run Grounding DINO on all manifest images without CLIP screening")
    parser.add_argument("--include-empty", action="store_true", help="Keep images with no detected target as COCO negatives")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0 or not 0.0 <= args.clip_threshold <= 1.0:
        parser.error("--threshold and --clip-threshold must be between 0 and 1")

    records = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = select_device()
    selected_records: list[dict] = []
    clip_metadata: dict[str, tuple[float, str]] = {}
    if args.no_clip:
        selected_records = records
        clip_metadata = {record["file_name"]: (0.0, "not-screened") for record in records}
        print(f"CLIP skipped; running Grounding DINO over all {len(records)} manifest images.")
    else:
        print(f"Loading CLIP screening model {CLIP_MODEL_ID} on {device}.")
        clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
        clip_model.eval()
        clip_texts = [text for _, text in CLIP_CLASSES]
        for index, record in enumerate(records, start=1):
            path = IMAGE_DIR / record["file_name"]
            if not path.is_file():
                continue
            with Image.open(path) as source:
                image = source.convert("RGB")
            clip_inputs = clip_processor(text=clip_texts, images=image, return_tensors="pt", padding=True)
            clip_inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in clip_inputs.items()}
            with torch.inference_mode():
                logits = clip_model(**clip_inputs).logits_per_image[0]
                probabilities = torch.softmax(logits, dim=0)
            best_index = int(torch.argmax(probabilities).item())
            target_probability = float(probabilities[:CLIP_POSITIVE_COUNT].sum().item())
            best_class = CLIP_CLASSES[best_index][0]
            clip_metadata[record["file_name"]] = (target_probability, best_class)
            if best_index < CLIP_POSITIVE_COUNT and target_probability >= args.clip_threshold:
                selected_records.append(record)
            else:
                print(f"[CLIP {index}/{len(records)}] excluded {record['file_name']} (top={best_class}, target={target_probability:.2f})")
        del clip_model, clip_processor
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        print(f"CLIP kept {len(selected_records)}/{len(records)} images for box detection.")

    print(f"Loading {MODEL_ID} on {device}; the first run downloads its weights if not cached.")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device)
    model.eval()
    postprocess_params = inspect.signature(processor.post_process_grounded_object_detection).parameters
    threshold_name = "box_threshold" if "box_threshold" in postprocess_params else "threshold"

    coco_images: list[dict] = []
    coco_annotations: list[dict] = []
    license_names = sorted({record.get("license", "") or "Unknown" for record in records})
    license_ids = {name: idx + 1 for idx, name in enumerate(license_names)}
    image_id = 0
    annotation_id = 0
    positive_images = 0

    for index, record in enumerate(selected_records, start=1):
        path = IMAGE_DIR / record["file_name"]
        if not path.is_file():
            print(f"[{index}/{len(selected_records)}] missing file: {record['file_name']}")
            continue
        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        inputs = processor(images=image, text=PROMPT, return_tensors="pt")
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            **{
                threshold_name: args.threshold,
                "text_threshold": max(0.20, args.threshold - 0.05),
                "target_sizes": [(height, width)],
            },
        )[0]

        detections = []
        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        text_labels = result.get("text_labels")
        if text_labels is None:
            raw_labels = result.get("labels")
            if raw_labels is not None and len(raw_labels) > 0 and isinstance(raw_labels[0], str):
                text_labels = raw_labels
        for detection_index, (box, score) in enumerate(zip(boxes, scores)):
            model_label = text_labels[detection_index].lower().strip() if text_labels else ""
            # If this Transformers version exposes text labels, keep only target-category results.
            # Explicit lookalike prompts above help the detector assign unrelated objects to their own labels.
            if model_label and not any(term in model_label for term in TARGET_LABEL_TERMS):
                continue
            x0, y0, x1, y1 = map(float, box)
            x0, x1 = max(0.0, min(x0, width)), max(0.0, min(x1, width))
            y0, y1 = max(0.0, min(y0, height)), max(0.0, min(y1, height))
            bbox_width, bbox_height = x1 - x0, y1 - y0
            if bbox_width <= 1 or bbox_height <= 1:
                continue
            detections.append({"bbox": [x0, y0, bbox_width, bbox_height], "score": float(score), "model_label": model_label or "industrial robotic arm"})
        detections = suppress_duplicates(detections)

        if not detections and not args.include_empty:
            print(f"[{index}/{len(selected_records)}] no target found; excluded {record['file_name']}")
            continue

        image_id += 1
        if detections:
            positive_images += 1
        coco_images.append({
            "id": image_id,
            "file_name": f"images/{record['file_name']}",
            "width": width,
            "height": height,
            "license": license_ids.get(record.get("license", "") or "Unknown", license_ids["Unknown"] if "Unknown" in license_ids else 1),
            "coco_url": record.get("source_page", ""),
            "source_file_url": record.get("image_url", ""),
            "clip_target_probability": round(clip_metadata[record["file_name"]][0], 4),
            "clip_top_class": clip_metadata[record["file_name"]][1],
        })
        for detection in detections:
            annotation_id += 1
            x0, y0, bbox_width, bbox_height = detection["bbox"]
            coco_annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(x0, 2), round(y0, 2), round(bbox_width, 2), round(bbox_height, 2)],
                "area": round(bbox_width * bbox_height, 2),
                "segmentation": [],
                "iscrowd": 0,
                "score": round(detection["score"], 4),
                "model_label": detection["model_label"],
            })
        print(f"[{index}/{len(selected_records)}] {record['file_name']}: {len(detections)} box(es)")

    output = {
        "info": {"description": "Draft industrial robotic arm annotations from Grounding DINO", "version": "1.0"},
        "licenses": [{"id": license_ids[name], "name": name, "url": ""} for name in license_names],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": 1, "name": "industrial robotic arm", "supercategory": "machinery"}],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {len(coco_images)} images and {len(coco_annotations)} boxes to {args.output}")
    print(f"Images with detections: {positive_images}/{len(records)} raw images. Review boxes; these are draft model labels.")


if __name__ == "__main__":
    main()
