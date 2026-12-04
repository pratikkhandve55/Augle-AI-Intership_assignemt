"""Evaluate the trained single-box detector on the leak-safe validation split."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from train_detector import (
    CocoDetectionDataset,
    ScratchGridDetector,
    collate_samples,
    decode_best,
    split_by_source,
)

ROOT = Path(__file__).resolve().parents[1]


def best_iou(pred: list[float], targets: list[list[float]]) -> float:
    if not targets:
        return 0.0
    px, py, pw, ph = pred
    best = 0.0
    for tx, ty, tw, th in targets:
        iw = max(0.0, min(px + pw, tx + tw) - max(px, tx))
        ih = max(0.0, min(py + ph, ty + th) - max(py, ty))
        intersection = iw * ih
        union = pw * ph + tw * th - intersection
        best = max(best, intersection / union if union > 0 else 0.0)
    return best


def metrics_at_threshold(records: list[dict], confidence: float, iou_threshold: float) -> dict:
    tp = fp = fn = empty_fp = empty_count = 0
    matched_ious: list[float] = []
    for record in records:
        target_count = record["target_count"]
        empty_count += target_count == 0
        if record["score"] < confidence:
            fn += target_count
        elif target_count and record["best_iou"] >= iou_threshold:
            tp += 1
            fn += target_count - 1
            matched_ious.append(record["best_iou"])
        else:
            fp += 1
            fn += target_count
            empty_fp += target_count == 0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "confidence_threshold": confidence,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "false_positives_on_empty_images": empty_fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "empty_image_false_positive_rate": empty_fp / empty_count if empty_count else 0.0,
        "mean_iou_of_matched_true_positives": float(np.mean(matched_ious)) if matched_ious else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", type=Path, default=ROOT / "data/preprocessed/instances.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/phase2/checkpoints/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/detector_evaluation.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dataset = CocoDetectionDataset(args.coco)
    _, validation_indices = split_by_source(dataset, args.val_fraction, args.seed)
    validation = Subset(dataset, validation_indices)
    loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, collate_fn=collate_samples)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = ScratchGridDetector().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    positive_images = empty_images = 0
    positive_ious: list[float] = []
    annotated_boxes = 0
    records: list[dict] = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            raw = model(images)
            boxes = decode_best(raw).cpu().tolist()
            scores = torch.sigmoid(raw[:, 0].flatten(1).amax(dim=1)).cpu().tolist()
            for predicted, score, target_tensor in zip(boxes, scores, batch["boxes"]):
                targets = target_tensor.tolist()
                annotated_boxes += len(targets)
                if targets:
                    positive_images += 1
                    iou = best_iou(predicted, targets)
                    positive_ious.append(iou)
                else:
                    empty_images += 1
                    iou = 0.0
                records.append({"score": score, "best_iou": iou, "target_count": len(targets)})
    selected = metrics_at_threshold(records, args.confidence_threshold, args.iou_threshold)
    threshold_sweep = [metrics_at_threshold(records, threshold, args.iou_threshold)
                       for threshold in (0.0, 0.1, 0.25, 0.5, 0.75)]
    source_groups = {int(dataset.images[i].get("source_image_id", dataset.images[i]["id"])) for i in validation_indices}
    report = {
        "evaluation": {
            "split": "source-grouped validation split",
            "seed": args.seed,
            "validation_fraction": args.val_fraction,
            "validation_records": len(validation_indices),
            "validation_source_groups": len(source_groups),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "confidence_threshold": args.confidence_threshold,
            "iou_threshold": args.iou_threshold,
        },
        "counts": {
            "annotated_boxes": annotated_boxes,
            "annotated_images": positive_images,
            "empty_images": empty_images,
            "true_positives": selected["true_positives"],
            "false_positives": selected["false_positives"],
            "false_negatives": selected["false_negatives"],
            "false_positives_on_empty_images": selected["false_positives_on_empty_images"],
        },
        "metrics": {
            "box_precision": selected["precision"],
            "box_recall": selected["recall"],
            "box_f1": selected["f1"],
            "mean_best_iou_on_annotated_images": float(np.mean(positive_ious)) if positive_ious else 0.0,
            "mean_iou_of_matched_true_positives": selected["mean_iou_of_matched_true_positives"],
            "empty_image_false_positive_rate": selected["empty_image_false_positive_rate"],
            "confidence_threshold_sweep": threshold_sweep,
        },
        "limitations": [
            "The annotations are draft labels and were previously found to contain false positives; these scores are not a reliable estimate of real-world accuracy.",
            "The model emits at most one box per image, so this is not COCO mAP and is not a full multi-object detector evaluation.",
            "Classification accuracy is not an appropriate single metric for object detection; precision, recall, F1, and IoU are reported instead.",
            "Augmented records are grouped by source image before splitting; validation variants do not represent independent scenes.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved evaluation report: {args.output}")


if __name__ == "__main__":
    main()
