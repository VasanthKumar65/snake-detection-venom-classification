#!/usr/bin/env python3
"""
train_frcnn_snake.py

Train a Faster R-CNN (ResNet50-FPN) snake detector using your COCO-style
annotations file (coco_snake_annotated.json) and Images folder.

- Single class: "snake" (id=1 in COCO JSON, but we treat it as 1 and background as 0)
- Splits data into train/val (90/10)
- Saves best model (lowest val loss) to output folder

Extras:
- --amp                : optional mixed-precision (faster on CUDA)
- --freeze-backbone    : freeze ResNet backbone (for fast fine-tuning stage)
- --resume PATH        : resume from a previous .pth (for 2nd stage)
- --max-samples N      : use only first N samples (for quick tests)
- --max-train-steps N  : stop each epoch after N iterations (for quick tests)

Example (full training, stage 1, fast, frozen backbone):

python train_frcnn_snake.py ^
  --images "C:\\...\\Snake_ML\\Images" ^
  --ann "C:\\...\\Snake_ML\\coco_snake_annotated.json" ^
  --out "C:\\...\\Snake_ML\\frcnn_stage1" ^
  --epochs 6 ^
  --batch-size 4 ^
  --device cuda ^
  --amp ^
  --freeze-backbone

Example (quick test run):

python train_frcnn_snake.py ^
  --images "C:\\...\\Snake_ML\\Images" ^
  --ann "C:\\...\\Snake_ML\\coco_snake_annotated.json" ^
  --out "C:\\...\\Snake_ML\\frcnn_test" ^
  --epochs 1 ^
  --batch-size 2 ^
  --device cuda ^
  --amp ^
  --max-samples 60 ^
  --max-train-steps 20
"""

import os
import json
import argparse
from typing import List, Dict, Any, Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torchvision.transforms import functional as F
import torchvision
from PIL import Image
from config import IMAGES_DIR, COCO_JSON, OUTPUTS_DIR


# ---------------- Dataset ----------------
class SnakeCocoDataset(Dataset):
    """
    Minimal COCO-like dataset for single-class 'snake' detection.

    Expects:
      - images_dir: folder with .jpg images
      - ann_path: COCO JSON (coco_snake_annotated.json)
    """

    def __init__(self, images_dir: str, ann_path: str):
        super().__init__()
        self.images_dir = images_dir

        with open(ann_path, "r") as f:
            coco = json.load(f)

        self.annotations = coco["annotations"]  # list of {image_id, bbox, category_id, ...}

        # Build mapping: image_id -> list of annotations
        self.ann_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in self.annotations:
            img_id = ann["image_id"]
            self.ann_by_img.setdefault(img_id, []).append(ann)

        # Every image in this dataset contains a snake, so an image with no box was simply
        # not annotated. Training on it would teach the model "no snake here" (or, with a
        # dummy box, a fake snake), so those images are skipped.
        all_images = coco["images"]
        self.images = [im for im in all_images if im["id"] in self.ann_by_img]
        skipped = len(all_images) - len(self.images)
        if skipped:
            print(f"[INFO] Skipping {skipped} images without annotations.")

        # One class: 'snake' (id=1)
        self.num_classes = 2  # background + snake

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        import torch  # local import

        img_info = self.images[idx]
        img_id = img_info["id"]
        file_name = img_info["file_name"]

        # Robust to "Images\\xxx.jpg" or full path or just "xxx.jpg"
        fname = os.path.basename(str(file_name).replace("\\", "/"))
        img_path = os.path.join(self.images_dir, fname)

        # Load image
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        anns = self.ann_by_img.get(img_id, [])

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for a in anns:
            # COCO bbox: [x, y, width, height]
            x, y, bw, bh = a["bbox"]
            x1 = float(x)
            y1 = float(y)
            x2 = float(x) + float(bw)
            y2 = float(y) + float(bh)

            # Safety clamp
            x1 = max(0.0, min(x1, w - 1))
            y1 = max(0.0, min(y1, h - 1))
            x2 = max(0.0, min(x2, w))
            y2 = max(0.0, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(1)  # snake
            areas.append((x2 - x1) * (y2 - y1))
            iscrowd.append(a.get("iscrowd", 0))

        if len(boxes) == 0:
            # Extra safety: dummy tiny box
            boxes = [[0.0, 0.0, 1.0, 1.0]]
            labels = [1]
            areas = [1.0]
            iscrowd = [0]

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        image_id = torch.tensor([img_id])

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": areas,
            "iscrowd": iscrowd,
        }

        # Simple transform: just ToTensor()
        img = F.to_tensor(img)

        return img, target


def collate_fn(batch):
    """
    Needed for detection models: list of (image, target) -> images list, targets list
    """
    images, targets = list(zip(*batch))
    return list(images), list(targets)


# ---------------- Model ----------------
def get_model(num_classes: int = 2):
    """
    Faster R-CNN with ResNet50-FPN backbone, pretrained on COCO.
    Replaces the head with num_classes (background + snake)
    """
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    return model


# ---------------- Training ----------------
def train_one_epoch(
    model,
    optimizer,
    data_loader,
    device,
    epoch: int,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    print_freq: int = 50,
    max_train_steps: Optional[int] = None,
):
    model.train()
    running_loss = 0.0
    count = 0
    step = 0

    for i, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        if use_amp and scaler is not None and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()

        loss_val = losses.item()
        running_loss += loss_val
        count += 1
        step += 1

        if (i + 1) % print_freq == 0:
            print(f"[Epoch {epoch}] Iter {i+1}/{len(data_loader)} - loss: {loss_val:.4f}")

        if max_train_steps is not None and step >= max_train_steps:
            print(f"[Epoch {epoch}] 🔎 Reached max_train_steps={max_train_steps}, stopping early.")
            break

    return running_loss / max(1, count)


@torch.no_grad()
def evaluate_loss(model, data_loader, device):
    """
    For val loss, we keep the model in TRAIN mode so it returns loss dict
    (that's how torchvision detection models work).
    We just disable gradients.
    """
    model.train()
    total_loss = 0.0
    count = 0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
        count += 1

    return total_loss / max(1, count)


# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=str, default=IMAGES_DIR,
                        help="Path to Images folder (e.g. C:/.../Snake_ML/Images)")
    parser.add_argument("--ann", type=str, default=COCO_JSON,
                        help="Path to COCO JSON (coco_snake_annotated.json)")
    parser.add_argument("--out", type=str, default=os.path.join(OUTPUTS_DIR, "detector_training"),
                        help="Output folder to save models/checkpoints")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--device", type=str, default="cuda",
                        help="cuda or cpu")

    # Extras
    parser.add_argument("--amp", action="store_true",
                        help="Use mixed-precision training (CUDA only)")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze ResNet backbone (for fine-tuning stage)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a .pth checkpoint to resume from")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Use only first N samples (for quick tests)")
    parser.add_argument("--max-train-steps", type=int, default=None,
                        help="Max number of train iterations per epoch (for quick tests)")

    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    if use_amp:
        print("[INFO] AMP enabled (mixed precision).")
    else:
        print("[INFO] AMP disabled (using full precision).")

    # Dataset
    base_dataset = SnakeCocoDataset(images_dir=args.images, ann_path=args.ann)

    # Optional: limit number of samples for quick tests
    if args.max_samples is not None and args.max_samples < len(base_dataset):
        indices = torch.randperm(len(base_dataset))[:args.max_samples].tolist()
        dataset = Subset(base_dataset, indices)
        print(f"[DEBUG] Using only {args.max_samples}/{len(base_dataset)} samples.")
    else:
        dataset = base_dataset

    # Train/val split (90/10)
    n_total = len(dataset)
    n_train = max(1, int(0.9 * n_total))
    n_val = max(1, n_total - n_train)
    # Fixed seed: stage 1 and stage 2 (--resume) must use the SAME train/val split,
    # otherwise stage-1 training images leak into the stage-2 validation set.
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    print(f"[INFO] Train={len(train_ds)}, Val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn
    )

    # Model
    model = get_model(num_classes=2)

    # Resume from checkpoint if provided
    if args.resume is not None and os.path.isfile(args.resume):
        print(f"[INFO] Resuming from checkpoint: {args.resume}")
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state)
    elif args.resume is not None:
        print(f"[WARN] --resume path not found: {args.resume}")

    # Freeze backbone if requested
    if args.freeze_backbone:
        print("[INFO] Freezing backbone parameters (fine-tuning detection head only).")
        for name, param in model.named_parameters():
            if name.startswith("backbone."):
                param.requires_grad = False

    model.to(device)

    # Only optimize parameters that require grad
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr,
                                momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=4, gamma=0.1
    )

    best_val_loss = float("inf")
    best_model_path = None

    for epoch in range(1, args.epochs + 1):
        print(f"\n========== Epoch {epoch}/{args.epochs} ==========")
        train_loss = train_one_epoch(
            model, optimizer, train_loader, device, epoch,
            scaler=scaler, use_amp=use_amp, print_freq=50,
            max_train_steps=args.max_train_steps
        )
        val_loss = evaluate_loss(model, val_loader, device)
        lr_scheduler.step()

        print(f"[RESULT] train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Save checkpoint every epoch
        ckpt_path = os.path.join(args.out, f"frcnn_snake_epoch{epoch}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[SAVE] Saved checkpoint: {ckpt_path}")

        # Track best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(args.out, "frcnn_snake_best.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"[BEST] New best model (val_loss={val_loss:.4f}) -> {best_model_path}")

    print("\n[TRAINING DONE]")
    if best_model_path:
        print(f"Best model: {best_model_path} (val_loss={best_val_loss:.4f})")
    else:
        print("No best model recorded (check training).")


if __name__ == "__main__":
    main()
