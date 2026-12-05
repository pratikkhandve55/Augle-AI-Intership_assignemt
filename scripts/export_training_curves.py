"""Export compact training/validation charts from TensorBoard scalar logs."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
BLUE = (190, 110, 40)  # BGR
ORANGE = (35, 125, 225)  # BGR
INK = (45, 45, 45)
GRID = (220, 220, 220)


def draw_panel(canvas: np.ndarray, rect: tuple[int, int, int, int], title: str,
               y_max: float, y_ticks: list[float], epochs: list[int],
               series: list[tuple[str, list[float], tuple[int, int, int]]],
               decimals: int = 2) -> None:
    x0, y0, width, height = rect
    cv2.putText(canvas, title, (x0, y0 - 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2, cv2.LINE_AA)
    left, right, top, bottom = x0 + 78, x0 + width - 18, y0 + 80, y0 + height - 90
    cv2.rectangle(canvas, (left, top), (right, bottom), INK, 1, cv2.LINE_AA)

    for tick in y_ticks:
        y = int(bottom - tick / y_max * (bottom - top))
        cv2.line(canvas, (left, y), (right, y), GRID, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{tick:.{decimals}f}", (x0, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, INK, 1, cv2.LINE_AA)

    for i, epoch in enumerate(epochs):
        x = int(left + i / max(1, len(epochs) - 1) * (right - left))
        cv2.line(canvas, (x, top), (x, bottom), (238, 238, 238), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(epoch), (x - 8, bottom + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INK, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Epoch", ((left + right) // 2 - 28, bottom + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 1, cv2.LINE_AA)

    for series_index, (label, values, color) in enumerate(series):
        points = []
        for i, value in enumerate(values):
            x = int(left + i / max(1, len(values) - 1) * (right - left))
            y = int(bottom - min(y_max, max(0.0, value)) / y_max * (bottom - top))
            points.append((x, y))
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 3, cv2.LINE_AA)
        for point in points:
            cv2.circle(canvas, point, 4, color, -1, cv2.LINE_AA)
        legend_x = left + series_index * 220
        legend_y = y0 + 58
        cv2.line(canvas, (legend_x, legend_y - 6), (legend_x + 30, legend_y - 6), color, 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (legend_x + 40, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"last {values[-1]:.4f}", (legend_x + 125, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, INK, 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, default=ROOT / "runs/phase2/tensorboard")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/training_curves.png")
    args = parser.parse_args()

    accumulator = EventAccumulator(str(args.logs), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    required = ("train/loss", "validation/loss", "train/mean_iou", "validation/mean_iou")
    missing = [tag for tag in required if tag not in tags]
    if missing:
        raise SystemExit(f"Missing TensorBoard scalar(s): {', '.join(missing)}")
    values = {tag: {event.step: float(event.value) for event in accumulator.Scalars(tag)} for tag in required}
    epochs = sorted(set.intersection(*(set(values[tag]) for tag in required)))
    if not epochs:
        raise SystemExit("No shared epoch steps found in TensorBoard scalars.")

    canvas = np.full((900, 1600, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Training results", (90, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, INK, 2, cv2.LINE_AA)
    cv2.putText(canvas, "TensorBoard metrics; validation split grouped by source image", (90, 108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1, cv2.LINE_AA)
    draw_panel(canvas, (90, 185, 660, 570), "Loss", 0.22, [0.0, 0.05, 0.10, 0.15, 0.20], epochs,
               [("Train", [values["train/loss"][e] for e in epochs], BLUE),
                ("Validation", [values["validation/loss"][e] for e in epochs], ORANGE)], decimals=2)
    draw_panel(canvas, (850, 185, 660, 570), "Mean IoU", 0.55, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], epochs,
               [("Train", [values["train/mean_iou"][e] for e in epochs], BLUE),
                ("Validation", [values["validation/mean_iou"][e] for e in epochs], ORANGE)], decimals=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        raise SystemExit(f"Could not write chart image: {args.output}")
    print(f"Saved training curves for epochs {epochs[0]}–{epochs[-1]}: {args.output}")


if __name__ == "__main__":
    main()
