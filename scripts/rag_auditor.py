"""Local COCO/metric RAG index with an OpenAI-compatible tool-calling auditor."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
COCO_PATH = ROOT / "data" / "annotations" / "instances.json"
METRICS_DIR = ROOT / "runs" / "phase2" / "tensorboard"
INDEX_DIR = ROOT / "data" / "rag_index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def collect_metric_chunks(log_dir: Path) -> list[str]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    if not log_dir.exists():
        return ["No TensorBoard metrics directory was found."]
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    values: dict[str, dict[int, float]] = {}
    for tag in tags:
        values[tag] = {event.step: float(event.value) for event in accumulator.Scalars(tag)}
    steps = sorted({step for series in values.values() for step in series})
    chunks = []
    for step in steps:
        row = {tag: series[step] for tag, series in values.items() if step in series}
        chunks.append(f"Training metrics at epoch {step}: " + json.dumps(row, sort_keys=True))
    return chunks or ["TensorBoard log directory exists, but contains no scalar metrics."]


def make_chunks(coco_path: Path, metrics_dir: Path) -> list[dict[str, Any]]:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in coco.get("images", [])}
    categories = {item["id"]: item["name"] for item in coco.get("categories", [])}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    chunks = [{"kind": "dataset_summary", "text": (
        f"COCO dataset has {len(images)} images, {len(coco.get('annotations', []))} annotations, "
        f"and categories {categories}. "
        f"{sum(bool(anns_by_image.get(i)) for i in images)} images have annotations; "
        f"{sum(not anns_by_image.get(i) for i in images)} have none."
    )}]
    annotations = coco.get("annotations", [])
    for start in range(0, len(annotations), 20):
        lines = []
        for ann in annotations[start:start + 20]:
            image = images.get(ann["image_id"], {})
            lines.append({"annotation_id": ann["id"], "image_id": ann["image_id"],
                          "file_name": image.get("file_name"), "category": categories.get(ann["category_id"], "unknown"),
                          "bbox_xywh": ann.get("bbox"), "area_px": ann.get("area"), "score": ann.get("score")})
        chunks.append({"kind": "coco_annotations", "text": "COCO annotation records: " + json.dumps(lines, ensure_ascii=False)})
    for text in collect_metric_chunks(metrics_dir):
        chunks.append({"kind": "training_metrics", "text": text})
    return chunks


def load_embedder(device: str):
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL).to(device).eval()
    return tokenizer, model


def embed_texts(texts: list[str], tokenizer, model, device: str) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), 32):
        batch = texts[start:start + 32]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = F.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.cpu().numpy().astype(np.float32))
    return np.concatenate(vectors, axis=0)


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_index(coco_path: Path, metrics_dir: Path, index_dir: Path) -> None:
    chunks = make_chunks(coco_path, metrics_dir)
    device = choose_device()
    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL} on {device}.")
    tokenizer, model = load_embedder(device)
    matrix = embed_texts([chunk["text"] for chunk in chunks], tokenizer, model, device)
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(index_dir / "vectors.npy", matrix)
    print(f"Saved local vector index: {len(chunks)} chunks at {index_dir}")


def dataset_stats(coco_path: Path) -> dict:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    anns = coco.get("annotations", [])
    images = coco.get("images", [])
    per_category = {category["id"]: {"name": category["name"], "count": 0} for category in coco.get("categories", [])}
    positive_images = set()
    for ann in anns:
        per_category.setdefault(ann["category_id"], {"name": "unknown", "count": 0})["count"] += 1
        positive_images.add(ann["image_id"])
    return {"images": len(images), "annotated_images": len(positive_images), "empty_images": len(images) - len(positive_images),
            "annotations": len(anns), "categories": list(per_category.values())}


def small_boxes(coco_path: Path, max_area_fraction: float = 0.001) -> dict:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = {image["id"]: image for image in coco.get("images", [])}
    suspicious = []
    for ann in coco.get("annotations", []):
        image = images.get(ann["image_id"], {})
        denom = max(1, image.get("width", 0) * image.get("height", 0))
        fraction = float(ann.get("area", 0)) / denom
        if fraction < max_area_fraction:
            suspicious.append({"annotation_id": ann["id"], "image_id": ann["image_id"],
                               "file_name": image.get("file_name"), "area_px": ann.get("area"),
                               "image_area_fraction": round(fraction, 6), "bbox": ann.get("bbox")})
    return {"threshold_fraction": max_area_fraction, "count": len(suspicious), "examples": suspicious[:30]}


def class_imbalance(coco_path: Path) -> dict:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    counts = {item["id"]: {"class": item["name"], "annotations": 0} for item in coco.get("categories", [])}
    for ann in coco.get("annotations", []):
        counts.setdefault(ann["category_id"], {"class": "unknown", "annotations": 0})["annotations"] += 1
    total = sum(item["annotations"] for item in counts.values())
    return {"total_annotations": total, "classes": [{**value, "fraction": value["annotations"] / total if total else 0.0} for value in counts.values()]}


def latest_metrics(metrics_dir: Path) -> dict:
    chunks = collect_metric_chunks(metrics_dir)
    return {"recent_metric_chunks": chunks[-10:]}


TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "compute_dataset_statistics", "description": "Count COCO images, annotated/empty images, annotations, and per-class counts.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "find_suspiciously_small_boxes", "description": "Find COCO boxes whose area is below a fraction of the image area.", "parameters": {"type": "object", "properties": {"max_area_fraction": {"type": "number", "description": "Flag boxes smaller than this fraction; default 0.001"}}, "required": []}}},
    {"type": "function", "function": {"name": "analyze_class_imbalance", "description": "Count and report class annotation fractions from COCO.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "read_training_metrics", "description": "Read recent TensorBoard loss, IoU, and learning-rate values.", "parameters": {"type": "object", "properties": {}, "required": []}}},
]


def run_tool(name: str, args: dict, coco_path: Path, metrics_dir: Path) -> dict:
    tools = {"compute_dataset_statistics": lambda: dataset_stats(coco_path),
             "find_suspiciously_small_boxes": lambda: small_boxes(coco_path, float(args.get("max_area_fraction", 0.001))),
             "analyze_class_imbalance": lambda: class_imbalance(coco_path),
             "read_training_metrics": lambda: latest_metrics(metrics_dir)}
    if name not in tools:
        return {"error": f"Unknown tool: {name}"}
    return tools[name]()


def print_verified_summary(question: str, coco_path: Path, metrics_dir: Path) -> None:
    """Print concise facts from source files, independent of LLM wording."""
    q = question.lower()
    print("\n[Verified summary]")
    if any(word in q for word in ("image", "annotation", "class", "dataset", "imbalance", "balanced")):
        stats = dataset_stats(coco_path)
        categories = stats["categories"]
        print(f"Images: {stats['images']}; annotated images: {stats['annotated_images']}; "
              f"empty images: {stats['empty_images']}; annotations: {stats['annotations']}.")
        if len(categories) == 1:
            print(f"There is one category ({categories[0]['name']}) with {categories[0]['count']} annotations. "
                  "Class imbalance across categories cannot be assessed with only one category; empty images are not another class.")
        elif categories:
            print("Per-category annotation counts: " + ", ".join(
                f"{item['name']}={item['count']}" for item in categories))
    if any(word in q for word in ("small", "box", "area", "threshold")):
        result = small_boxes(coco_path)
        print(f"Boxes below {result['threshold_fraction']:.3%} of image area: {result['count']}.")
    if any(word in q for word in ("metric", "loss", "iou", "training", "validation", "epoch")):
        rows = latest_metrics(metrics_dir)["recent_metric_chunks"]
        if rows:
            last = rows[-1]
            if ": " in last:
                epoch_text, payload = last.split(": ", 1)
                try:
                    values = json.loads(payload)
                    print(f"{epoch_text}: validation loss={values.get('validation/loss')}, "
                          f"validation mean IoU={values.get('validation/mean_iou')}, "
                          f"training loss={values.get('train/loss')}, "
                          f"training mean IoU={values.get('train/mean_iou')}.")
                except json.JSONDecodeError:
                    print(last)
            else:
                print(last)


def query_auditor(question: str, coco_path: Path, metrics_dir: Path, index_dir: Path, top_k: int, model_name: str) -> None:
    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key = os.environ.get("OPENAI_API_KEY") or ("ollama" if "localhost" in base_url or "127.0.0.1" in base_url else None)
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY for the remote provider, or use local Ollama at http://localhost:11434/v1.")
    if not (index_dir / "vectors.npy").exists():
        raise SystemExit("Vector index missing; run: python scripts/rag_auditor.py build")
    device = choose_device()
    tokenizer, embed_model = load_embedder(device)
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    matrix = np.load(index_dir / "vectors.npy")
    query_vector = embed_texts([question], tokenizer, embed_model, device)[0]
    scores = matrix @ query_vector
    selected = np.argsort(scores)[::-1][:top_k]
    context = "\n\n".join(f"[chunk {i}; {chunks[i]['kind']}; similarity={scores[i]:.3f}] {chunks[i]['text']}" for i in selected)

    from openai import OpenAI
    client_args = {"api_key": api_key, "base_url": base_url}
    client = OpenAI(**client_args)
    system = ("You are a dataset and training auditor. Answer from retrieved evidence and Python tool results. "
              "Use Python tools for exact statistics or calculations. Only report numeric values present in retrieved evidence or tool results; "
              "never infer additional classes from empty or unannotated images. Distinguish image counts from annotation counts. "
              "Call out that empty images are not evidence of other classes. Do not describe bounding-box detection as segmentation. "
              "Describe metric trends without claiming good generalization when validation is noisy or labels are draft quality. "
              "Never claim a structurally valid COCO file proves semantic labels are correct. Cite retrieved chunks as [chunk N].")
    messages = [{"role": "system", "content": system + "\n\nRetrieved evidence:\n" + context}, {"role": "user", "content": question}]
    seen_calls: set[tuple[str, str]] = set()
    for _ in range(5):
        response = client.chat.completions.create(model=model_name, messages=messages, tools=TOOL_DEFINITIONS, tool_choice="auto", temperature=0)
        message = response.choices[0].message
        if not message.tool_calls:
            print(message.content or "(No response text)")
            print_verified_summary(question, coco_path, metrics_dir)
            return
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            call_key = (call.function.name, json.dumps(args, sort_keys=True))
            if call_key in seen_calls:
                print(f"\n[Notice] The model repeated {call.function.name} with the same arguments; stopping duplicate tool calls.")
                print_verified_summary(question, coco_path, metrics_dir)
                return
            seen_calls.add(call_key)
            result = run_tool(call.function.name, args, coco_path, metrics_dir)
            print(f"\n[Python tool call] {call.function.name}({json.dumps(args, sort_keys=True)})")
            print("[Python tool result] " + json.dumps(result, sort_keys=True))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    raise RuntimeError("Tool-calling loop exceeded 5 rounds")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Chunk and embed COCO plus TensorBoard metrics")
    build.add_argument("--coco", type=Path, default=COCO_PATH)
    build.add_argument("--metrics", type=Path, default=METRICS_DIR)
    build.add_argument("--index", type=Path, default=INDEX_DIR)
    query = sub.add_parser("query", help="Ask a natural-language audit question")
    query.add_argument("question")
    query.add_argument("--coco", type=Path, default=COCO_PATH)
    query.add_argument("--metrics", type=Path, default=METRICS_DIR)
    query.add_argument("--index", type=Path, default=INDEX_DIR)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "qwen3:1.7b"))
    args = parser.parse_args()
    if args.command == "build":
        build_index(args.coco, args.metrics, args.index)
    else:
        query_auditor(args.question, args.coco, args.metrics, args.index, args.top_k, args.model)


if __name__ == "__main__":
    main()
