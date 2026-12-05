"""Export lightweight README previews from annotation reviews and TensorBoard."""
from __future__ import annotations

import argparse
import io
import shutil
from pathlib import Path

from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, default=ROOT / "runs/phase2/tensorboard")
    parser.add_argument("--review-image", type=Path, default=ROOT / "data/review/annotations/annotation_review_01.jpg")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.review_image.exists():
        review_target = args.output_dir / "annotation_review_sample.jpg"
        shutil.copyfile(args.review_image, review_target)
        print(f"Saved annotation review preview: {review_target}")
    else:
        print(f"Review sheet not found; skipped: {args.review_image}")

    if not args.logs.exists():
        print(f"TensorBoard logs not found; skipped: {args.logs}")
        return
    accumulator = EventAccumulator(str(args.logs), size_guidance={"images": 0})
    accumulator.Reload()
    tag = "samples/train_gt_green_pred_red"
    if tag not in accumulator.Tags().get("images", []):
        print(f"TensorBoard sample image tag not found: {tag}")
        return
    events = accumulator.Images(tag)
    if not events:
        print("No TensorBoard sample images found.")
        return
    event = max(events, key=lambda item: item.step)
    image = Image.open(io.BytesIO(event.encoded_image_string)).convert("RGB")
    sample_target = args.output_dir / "training_sample.png"
    image.save(sample_target, optimize=True)
    print(f"Saved epoch {event.step} training sample preview: {sample_target}")


if __name__ == "__main__":
    main()
