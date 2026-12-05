"""Lightweight FastAPI dashboard and deterministic audit API for Render."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "data" / "annotations" / "instances.json"
EVALUATION_PATH = ROOT / "reports" / "detector_evaluation.json"
REPORTS_PATH = ROOT / "reports"
WEB_PATH = ROOT / "web"

app = FastAPI(
    title="Robotic Arm Pipeline Auditor",
    description="Dataset summary, detector evaluation, and evidence-backed audit endpoints.",
    version="1.0.0",
)
app.mount("/reports", StaticFiles(directory=REPORTS_PATH), name="reports")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_statistics() -> dict[str, Any]:
    coco = read_json(COCO_PATH)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = {item["id"]: item["name"] for item in coco.get("categories", [])}
    annotated_image_ids = {item["image_id"] for item in annotations}
    category_counts: dict[int, int] = {category_id: 0 for category_id in categories}
    for annotation in annotations:
        category_counts[annotation["category_id"]] = category_counts.get(annotation["category_id"], 0) + 1
    boxes = []
    small_boxes = []
    for annotation in annotations:
        image = next((record for record in images if record["id"] == annotation["image_id"]), None)
        if not image:
            continue
        x, y, width, height = annotation["bbox"]
        image_area = max(1, int(image["width"]) * int(image["height"]))
        fraction = float(annotation.get("area", width * height)) / image_area
        boxes.append(fraction)
        if fraction < 0.001:
            small_boxes.append(annotation["id"])
    return {
        "images": len(images),
        "annotated_images": len(annotated_image_ids),
        "empty_images": len(images) - len(annotated_image_ids),
        "annotations": len(annotations),
        "categories": [
            {"name": categories[category_id], "annotations": count}
            for category_id, count in category_counts.items()
        ],
        "class_balance_assessable": len(categories) > 1,
        "boxes_below_0_1_percent_image_area": len(small_boxes),
        "box_area_fraction_median": sorted(boxes)[len(boxes) // 2] if boxes else None,
    }


def evaluation_results() -> dict[str, Any]:
    return read_json(EVALUATION_PATH)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_PATH / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    return {"dataset": dataset_statistics(), "evaluation": evaluation_results()}


@app.get("/api/audit")
def audit(question: str = Query(min_length=1, max_length=500)) -> dict[str, Any]:
    """Run deterministic Python audit tools and return their evidence."""
    query = question.lower()
    tools: list[dict[str, Any]] = []
    dataset_terms = ("image", "annotation", "class", "dataset", "balance", "empty")
    box_terms = ("small", "box", "area", "threshold")
    metric_terms = ("metric", "loss", "iou", "training", "validation", "model", "precision", "recall", "f1")

    if any(term in query for term in dataset_terms):
        tools.append({"tool": "compute_dataset_statistics", "result": dataset_statistics()})
    if any(term in query for term in box_terms):
        stats = dataset_statistics()
        tools.append({
            "tool": "find_suspiciously_small_boxes",
            "result": {"threshold_fraction": 0.001, "count": stats["boxes_below_0_1_percent_image_area"]},
        })
    if any(term in query for term in metric_terms):
        tools.append({"tool": "read_detector_evaluation", "result": evaluation_results()})
    if not tools:
        tools.append({"tool": "compute_dataset_statistics", "result": dataset_statistics()})

    return {
        "question": question,
        "mode": "deterministic Python audit",
        "answer": "The evidence below is computed from the committed COCO annotations and held-out evaluation report. The project labels are drafts; interpret detector scores as preliminary.",
        "tools_used": [item["tool"] for item in tools],
        "evidence": tools,
    }
