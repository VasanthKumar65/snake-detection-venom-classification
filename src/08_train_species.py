import os, json, argparse, joblib
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from config import IMAGES_DIR, TRAIN_CSV, VAL_CSV, TEST_CSV, SPECIES_DIR

# ---------------- CONFIG ----------------
IMG_SIZE = 224
NUM_WORKERS = 6

# ---------------- DATASET ----------------
class SnakeDataset(Dataset):
    def __init__(self, csv_file, transforms, encoders, img_root=IMAGES_DIR):
        self.df = pd.read_csv(csv_file)
        self.img_root = img_root
        self.transforms = transforms
        self.encoders = encoders

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # build path from image id so the project works from any folder
        img_path = os.path.join(self.img_root, str(row["uuid_image"]))
        image = Image.open(img_path).convert("RGB")
        image = self.transforms(image)

        family  = self.encoders["family"].transform([row["family"]])[0]
        genus   = self.encoders["genus"].transform([row["genus"]])[0]
        species = self.encoders["species"].transform([row["binomial"]])[0]

        return image, family, genus, species

# ---------------- MODEL ----------------
class HierarchicalEffNet(nn.Module):
    def __init__(self, n_family, n_genus, n_species):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained("efficientnet-b3")
        feat_dim = self.backbone._fc.in_features
        self.backbone._fc = nn.Identity()

        self.family_head  = nn.Linear(feat_dim, n_family)
        self.genus_head   = nn.Linear(feat_dim, n_genus)
        self.species_head = nn.Linear(feat_dim, n_species)

    def forward(self, x):
        feats = self.backbone(x)
        return (
            self.family_head(feats),
            self.genus_head(feats),
            self.species_head(feats)
        )

# ---------------- TRAIN ----------------
def train_epoch(model, loader, optimizer, scaler, device):
    model.train()
    ce = nn.CrossEntropyLoss()
    total_loss = 0

    for x, f, g, s in tqdm(loader, leave=False):
        x, f, g, s = x.to(device), f.to(device), g.to(device), s.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            pf, pg, ps = model(x)
            loss = (
                0.5 * ce(pf, f) +
                0.3 * ce(pg, g) +
                0.2 * ce(ps, s)
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)

# ---------------- EVAL ----------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    pf_all, pg_all, ps_all = [], [], []
    f_gt, g_gt, s_gt = [], [], []

    for x, f, g, s in tqdm(loader, leave=False):
        x = x.to(device)
        pf, pg, ps = model(x)

        pf_all.extend(pf.argmax(1).cpu().numpy())
        pg_all.extend(pg.argmax(1).cpu().numpy())
        ps_all.extend(ps.argmax(1).cpu().numpy())

        f_gt.extend(f.numpy())
        g_gt.extend(g.numpy())
        s_gt.extend(s.numpy())

    return {
        "family_acc":  accuracy_score(f_gt, pf_all),
        "genus_acc":   accuracy_score(g_gt, pg_all),
        "species_acc": accuracy_score(s_gt, ps_all),
        "species_f1":  f1_score(s_gt, ps_all, average="macro")
    }

# ---------------- MAIN ----------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] Device:", device)

    train_df = pd.read_csv(args.train_csv)

    encoders = {
        "family":  LabelEncoder().fit(train_df["family"]),
        "genus":   LabelEncoder().fit(train_df["genus"]),
        "species": LabelEncoder().fit(train_df["binomial"])
    }

    os.makedirs(args.out_dir, exist_ok=True)
    joblib.dump(encoders, os.path.join(args.out_dir, "label_encoders.pkl"))

    train_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    eval_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = SnakeDataset(args.train_csv, train_tfm, encoders, args.img_root)
    val_ds   = SnakeDataset(args.val_csv, eval_tfm, encoders, args.img_root)
    test_ds  = SnakeDataset(args.test_csv, eval_tfm, encoders, args.img_root)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    model = HierarchicalEffNet(
        len(encoders["family"].classes_),
        len(encoders["genus"].classes_),
        len(encoders["species"].classes_)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_acc = 0
    history = []

    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, scaler, device)
        metrics = evaluate(model, val_loader, device)
        scheduler.step()

        print(
            f"[EPOCH {epoch+1}] "
            f"Loss={loss:.4f} | "
            f"Family={metrics['family_acc']:.3f} | "
            f"Genus={metrics['genus_acc']:.3f} | "
            f"Species={metrics['species_acc']:.3f}"
        )

        history.append(metrics)

        if metrics["species_acc"] > best_acc:
            best_acc = metrics["species_acc"]
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_model.pth"))

    print("\n[FINAL TEST] (best checkpoint)")
    model.load_state_dict(torch.load(os.path.join(args.out_dir, "best_model.pth"), map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    print(test_metrics)

    json.dump(test_metrics, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=2)

# ---------------- CLI ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=TRAIN_CSV)
    ap.add_argument("--val-csv", default=VAL_CSV)
    ap.add_argument("--test-csv", default=TEST_CSV)
    ap.add_argument("--img-root", default=IMAGES_DIR)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out-dir", default=SPECIES_DIR)
    args = ap.parse_args()

    main(args)
