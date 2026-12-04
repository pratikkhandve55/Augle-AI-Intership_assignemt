"""Train a small single-class grid detector from scratch on preprocessed COCO data."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COCO = ROOT / "data" / "preprocessed" / "instances.json"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class CocoDetectionDataset(Dataset):
    """Reads COCO image/annotation records and normalized CHW arrays."""
    def __init__(self, annotation_file: Path, input_size: int = 224):
        self.annotation_file = annotation_file
        self.root = annotation_file.parent
        coco = json.loads(annotation_file.read_text(encoding="utf-8"))
        self.images = sorted(coco["images"], key=lambda item: item["id"])
        self.annotations: dict[int, list[dict]] = defaultdict(list)
        for ann in coco["annotations"]:
            self.annotations[ann["image_id"]].append(ann)
        self.input_size = input_size
        self.by_id = {image["id"]: image for image in self.images}
        for ann in coco["annotations"]:
            if ann["image_id"] not in self.by_id:
                raise ValueError(f"Annotation {ann['id']} references missing image {ann['image_id']}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        record = self.images[index]
        array_path = self.root / record["normalized_file"]
        image = torch.from_numpy(np.load(array_path).astype(np.float32, copy=False))
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"Expected normalized CHW RGB array: {array_path}")
        old_h, old_w = image.shape[1:]
        image = F.interpolate(image.unsqueeze(0), size=(self.input_size, self.input_size), mode="bilinear", align_corners=False).squeeze(0)
        sx, sy = self.input_size / old_w, self.input_size / old_h
        boxes = []
        for ann in self.annotations.get(record["id"], []):
            x, y, width, height = ann["bbox"]
            boxes.append([x * sx / self.input_size, y * sy / self.input_size,
                          width * sx / self.input_size, height * sy / self.input_size])
        source_group = record.get("source_image_id", record["id"])
        return {"image": image, "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "image_id": int(record["id"]), "source_group": int(source_group)}


def collate_samples(samples: list[dict]) -> dict:
    return {"images": torch.stack([sample["image"] for sample in samples]),
            "boxes": [sample["boxes"] for sample in samples],
            "image_ids": [sample["image_id"] for sample in samples],
            "source_groups": [sample["source_group"] for sample in samples]}


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                                 nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class ScratchGridDetector(nn.Module):
    """Five-stage custom CNN; each grid cell predicts objectness and one box."""
    def __init__(self):
        super().__init__()
        channels = [32, 64, 128, 192, 256]
        layers: list[nn.Module] = [ConvBlock(3, channels[0], stride=2), ResidualBlock(channels[0])]
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            layers.extend([ConvBlock(in_channels, out_channels, stride=2), ResidualBlock(out_channels)])
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels[-1], 5, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


def encode_targets(boxes_batch: list[torch.Tensor], grid: int, device: torch.device):
    batch = len(boxes_batch)
    objectness = torch.zeros((batch, 1, grid, grid), device=device)
    box_target = torch.zeros((batch, 4, grid, grid), device=device)
    positive = torch.zeros((batch, 1, grid, grid), dtype=torch.bool, device=device)
    for b, boxes in enumerate(boxes_batch):
        for box in boxes:
            x, y, width, height = box.tolist()
            center_x, center_y = x + width / 2, y + height / 2
            gx, gy = min(int(center_x * grid), grid - 1), min(int(center_y * grid), grid - 1)
            # This head represents one object per cell; preserve the largest box if centers collide.
            if positive[b, 0, gy, gx] and width * height <= box_target[b, 2, gy, gx] * box_target[b, 3, gy, gx]:
                continue
            objectness[b, 0, gy, gx] = 1.0
            positive[b, 0, gy, gx] = True
            box_target[b, :, gy, gx] = torch.tensor([center_x * grid - gx, center_y * grid - gy, width, height], device=device)
    return objectness, box_target, positive


def detector_loss(prediction: torch.Tensor, boxes_batch: list[torch.Tensor]):
    grid = prediction.shape[-1]
    object_target, box_target, positive = encode_targets(boxes_batch, grid, prediction.device)
    logits = prediction[:, :1]
    bce = F.binary_cross_entropy_with_logits(logits, object_target, reduction="none")
    probability = torch.sigmoid(logits)
    pt = probability * object_target + (1 - probability) * (1 - object_target)
    alpha = 0.75 * object_target + 0.25 * (1 - object_target)
    object_loss = (alpha * (1 - pt).pow(2) * bce).mean()
    predicted_boxes = torch.sigmoid(prediction[:, 1:])
    if positive.any():
        box_loss = F.smooth_l1_loss(predicted_boxes.permute(0, 2, 3, 1)[positive[:, 0]],
                                    box_target.permute(0, 2, 3, 1)[positive[:, 0]])
    else:
        box_loss = prediction.sum() * 0
    return object_loss + 5.0 * box_loss, object_loss.detach(), box_loss.detach()


def decode_best(prediction: torch.Tensor) -> torch.Tensor:
    """Return one normalized xywh box per image from the highest-objectness cell."""
    batch, _, grid_h, grid_w = prediction.shape
    scores = prediction[:, 0].flatten(1)
    indices = scores.argmax(dim=1)
    gy, gx = indices // grid_w, indices % grid_w
    values = torch.sigmoid(prediction[:, 1:]).permute(0, 2, 3, 1)[torch.arange(batch, device=prediction.device), gy, gx]
    cx = (gx.float() + values[:, 0]) / grid_w
    cy = (gy.float() + values[:, 1]) / grid_h
    width, height = values[:, 2], values[:, 3]
    x = (cx - width / 2).clamp(0, 1)
    y = (cy - height / 2).clamp(0, 1)
    x2, y2 = (cx + width / 2).clamp(0, 1), (cy + height / 2).clamp(0, 1)
    return torch.stack([x, y, (x2 - x).clamp(min=0), (y2 - y).clamp(min=0)], dim=1)


def mean_best_iou(pred_boxes: torch.Tensor, target_batch: list[torch.Tensor]) -> float:
    values = []
    for pred, targets in zip(pred_boxes, target_batch):
        if not len(targets):
            continue
        px, py, pw, ph = pred.tolist()
        best = 0.0
        for target in targets:
            tx, ty, tw, th = target.tolist()
            iw = max(0.0, min(px + pw, tx + tw) - max(px, tx))
            ih = max(0.0, min(py + ph, ty + th) - max(py, ty))
            inter = iw * ih
            union = pw * ph + tw * th - inter
            best = max(best, inter / union if union > 0 else 0.0)
        values.append(best)
    return float(np.mean(values)) if values else 0.0


def split_by_source(dataset: CocoDetectionDataset, val_fraction: float, seed: int):
    groups: dict[int, list[int]] = defaultdict(list)
    for index, record in enumerate(dataset.images):
        groups[int(record.get("source_image_id", record["id"]))].append(index)
    source_ids = sorted(groups)
    if len(source_ids) < 2:
        raise ValueError("Need at least two distinct source_image_id values for a leak-safe train/validation split")
    rng = random.Random(seed)
    rng.shuffle(source_ids)
    val_count = max(1, min(len(source_ids) - 1, round(len(source_ids) * val_fraction)))
    val_sources = set(source_ids[:val_count])
    train_indices = [i for source_id, indices in groups.items() if source_id not in val_sources for i in indices]
    val_indices = [i for source_id, indices in groups.items() if source_id in val_sources for i in indices]
    return train_indices, val_indices


def draw_sample(image_tensor: torch.Tensor, target_boxes: torch.Tensor, predicted_box: torch.Tensor) -> torch.Tensor:
    image = (image_tensor.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    canvas = Image.fromarray((image * 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    h, w = image.shape[:2]
    for x, y, bw, bh in target_boxes.tolist():
        draw.rectangle((x * w, y * h, (x + bw) * w, (y + bh) * h), outline="lime", width=2)
    x, y, bw, bh = predicted_box.tolist()
    draw.rectangle((x * w, y * h, (x + bw) * w, (y + bh) * h), outline="red", width=2)
    return torch.from_numpy(np.array(canvas).copy()).permute(2, 0, 1).float() / 255


def run_epoch(model, loader, optimizer, device, training: bool):
    model.train(training)
    loss_sum = object_sum = box_sum = iou_sum = 0.0
    count = 0
    fixed_sample = None
    for batch in loader:
        images = batch["images"].to(device)
        boxes = batch["boxes"]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(images)
            loss, object_loss, box_loss = detector_loss(predictions, boxes)
            if training:
                loss.backward()
                optimizer.step()
        decoded = decode_best(predictions.detach())
        batch_iou = mean_best_iou(decoded.cpu(), boxes)
        n = images.shape[0]
        loss_sum += float(loss.detach()) * n
        object_sum += float(object_loss) * n
        box_sum += float(box_loss) * n
        iou_sum += batch_iou * n
        count += n
        if fixed_sample is None:
            fixed_sample = (images[0].detach().cpu(), boxes[0], decoded[0].detach().cpu())
    return {"loss": loss_sum / max(1, count), "object_loss": object_sum / max(1, count),
            "box_loss": box_sum / max(1, count), "mean_iou": iou_sum / max(1, count), "sample": fixed_sample}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "phase2")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dataset = CocoDetectionDataset(args.coco)
    train_idx, val_idx = split_by_source(dataset, args.val_fraction, args.seed)
    train_set, val_set = Subset(dataset, train_idx), Subset(dataset, val_idx)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_samples)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_samples)
    model = ScratchGridDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    writer = SummaryWriter(log_dir=str(args.run_dir / "tensorboard"))
    checkpoint_dir = args.run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    stale_epochs = 0
    best_path = checkpoint_dir / "best.pt"
    print(f"Device={device}; train={len(train_set)} augmented samples; validation={len(val_set)} augmented samples")
    print(f"Train source groups={len({dataset.images[i].get('source_image_id', dataset.images[i]['id']) for i in train_idx})}; validation source groups={len({dataset.images[i].get('source_image_id', dataset.images[i]['id']) for i in val_idx})}")

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, training=True)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, optimizer, device, training=False)
        scheduler.step(val_metrics["loss"])
        lr = optimizer.param_groups[0]["lr"]
        for name in ("loss", "object_loss", "box_loss", "mean_iou"):
            writer.add_scalar(f"train/{name}", train_metrics[name], epoch)
            writer.add_scalar(f"validation/{name}", val_metrics[name], epoch)
        writer.add_scalar("train/learning_rate", lr, epoch)
        if train_metrics["sample"]:
            image, gt_boxes, pred_box = train_metrics["sample"]
            writer.add_image("samples/train_gt_green_pred_red", draw_sample(image, gt_boxes, pred_box), epoch)
        print(f"epoch {epoch:03d}: train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} val_mean_iou={val_metrics['mean_iou']:.3f} lr={lr:.2e}")

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            stale_epochs = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "validation_loss": best_val, "seed": args.seed}, best_path)
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            print(f"Early stopping after {epoch} epochs; best checkpoint: {best_path}")
            break

    writer.close()
    print(f"Best checkpoint: {best_path}; TensorBoard logs: {args.run_dir / 'tensorboard'}")


if __name__ == "__main__":
    main()
