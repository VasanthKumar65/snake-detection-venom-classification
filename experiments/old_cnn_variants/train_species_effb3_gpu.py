#!/usr/bin/env python3
"""
train_species_effb3_gpu.py

EfficientNet-B3 based snake species classification
Optimized for large datasets (~42K images)
"""

import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from efficientnet_pytorch import EfficientNet

# -------------------- PERFORMANCE FLAGS --------------------
torch.backends.cudnn.benchmark = True

# -------------------- DATASET --------------------
class SnakeSpeciesDataset(Dataset):
    def __init__(self, csv_file, img_root, transform, label_encoder):
        self.df = pd.read_csv(csv_file)
        self.img_root = img_root
        self.transform = transform
        self.labels = label_encoder.transform(self.df["binomial"])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_root, row["real_image_path"])
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        return img, self.labels[idx]

# -------------------- MODEL --------------------
def build_model(num_classes):
    model = EfficientNet.from_pretrained("efficientnet-b3")
    in_features = model._fc.in_features
    model._fc = nn.Linear(in_features, num_classes)
    return model

# -------------------- METRICS --------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        p = logits.argmax(1)
        preds.extend(p.cpu().numpy())
        gts.extend(y.cpu().numpy())
    return {
        "accuracy": accuracy_score(gts, preds),
        "macro_f1": f1_score(gts, preds, average="macro"),
        "report": classification_report(gts, preds, zero_division=0)
    }

# -------------------- MAIN --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--out", default="species_effb3_output")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--test-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("[INFO] Device:", device)

    # -------------------- LABEL ENCODING --------------------
    full_df = pd.concat([
        pd.read_csv(args.train_csv),
        pd.read_csv(args.val_csv),
        pd.read_csv(args.test_csv)
    ])
    le = LabelEncoder()
    le.fit(full_df["binomial"])
    num_classes = len(le.classes_)
    print("[INFO] Species classes:", num_classes)

    # -------------------- TRANSFORMS --------------------
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    # -------------------- DATA LOADERS --------------------
    train_ds = SnakeSpeciesDataset(args.train_csv, args.img_root, train_tf, le)
    val_ds   = SnakeSpeciesDataset(args.val_csv, args.img_root, val_tf, le)
    test_ds  = SnakeSpeciesDataset(args.test_csv, args.img_root, val_tf, le)

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True, num_workers=8,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch,
                            shuffle=False, num_workers=8,
                            pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch,
                             shuffle=False, num_workers=8,
                             pin_memory=True)

    # -------------------- MODEL --------------------
    model = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # -------------------- TRAIN --------------------
    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())

        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["macro_f1"])

        print(
            f"[EPOCH {epoch}] "
            f"Loss={np.mean(losses):.4f} | "
            f"Val Acc={val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(),
                       os.path.join(args.out, "species_effb3_best.pth"))

        if args.test_run:
            print("[TEST RUN] Early exit.")
            break

    # -------------------- TEST --------------------
    print("\n[FINAL TEST]")
    test_metrics = evaluate(model, test_loader, device)
    print(test_metrics["report"])

    pd.DataFrame([test_metrics]).to_csv(
        os.path.join(args.out, "test_metrics.csv"), index=False
    )

    print("[DONE] Training complete.")

if __name__ == "__main__":
    main()
