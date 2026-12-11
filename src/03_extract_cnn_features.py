"""
03_extract_cnn_features.py

Extracts 1536-D EfficientNet-B3 embeddings for the train / val / test splits.

IMPORTANT: uses exactly the same backbone and preprocessing as inference
(src/predict_image.py and src/pipeline.py), so the classifier is trained on the
same kind of features it sees at prediction time:
    efficientnet_pytorch "efficientnet-b3" (ImageNet)
    Resize(256) -> CenterCrop(224) -> ImageNet mean/std normalisation
    extract_features() -> global average pooling -> 1536-D vector

- The minority (venomous) class in the TRAIN split is balanced with
  Albumentations augmentation. Val / test are never augmented.
- Output (joblib):
    features/cnn/features_cnn_{train,val,test}.pkl -> {"X": (N,1536), "ids": [...], "y": (N,)}
"""

import os
import math
import time
import random
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter
from PIL import Image
import albumentations as A
import torch
import torch.nn.functional as F
from torchvision import transforms
from efficientnet_pytorch import EfficientNet

from config import IMAGES_DIR, TRAIN_CSV, VAL_CSV, TEST_CSV, CNN_FEATURES_DIR

# -------------------- CONFIG --------------------
OUT_DIR = CNN_FEATURES_DIR
BACKBONE_NAME = "efficientnet-b3"
BATCH_SIZE = 32
MAX_AUG_TIMES = 8          # max copies per minority image (1 original + augmented)
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Same transform as inference (predict_image.py / pipeline.py)
INFER_TFM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# -------------------- AUGMENTATION (train minority class only) --------------------
augmenter = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.15),
    A.RandomRotate90(p=0.3),
    A.Rotate(limit=25, p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
    A.ColorJitter(p=0.3),
    A.MotionBlur(blur_limit=3, p=0.1),
    A.GaussNoise(std_range=(0.01, 0.03), p=0.1),   # albumentations >= 2.0 API
])


# -------------------- HELPERS --------------------
def resolve_image_path(uuid, images_dir, exts=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
    """Find the image file for an id (with or without extension)."""
    cand = os.path.join(images_dir, uuid)
    if os.path.splitext(uuid)[1].lower() in exts and os.path.exists(cand):
        return cand
    for ext in exts:
        if os.path.exists(cand + ext):
            return cand + ext
    return cand if os.path.exists(cand) else None


def load_backbone():
    model = EfficientNet.from_pretrained(BACKBONE_NAME)
    model.eval().to(DEVICE)
    return model


@torch.no_grad()
def embed_batch(model, pil_images):
    x = torch.stack([INFER_TFM(im) for im in pil_images]).to(DEVICE)
    feats = model.extract_features(x)
    pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
    return pooled.cpu().numpy().astype(np.float32)


def iter_images(paths, aug_times=1):
    """Yield (row_index, PIL image). Copy 0 is the original, the rest are augmented."""
    for i, p in enumerate(paths):
        if p is None:
            continue
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"[WARN] failed to load {p}: {e}")
            continue
        yield i, img
        if aug_times > 1:
            arr = np.asarray(img)
            for _ in range(aug_times - 1):
                yield i, Image.fromarray(augmenter(image=arr)["image"])


def extract(model, paths, aug_times=1, desc=""):
    feats, rows, batch, batch_rows = [], [], [], []
    total = sum(p is not None for p in paths) * aug_times
    for i, img in tqdm(iter_images(paths, aug_times), total=total, desc=desc):
        batch.append(img); batch_rows.append(i)
        if len(batch) == BATCH_SIZE:
            feats.append(embed_batch(model, batch)); rows.extend(batch_rows)
            batch, batch_rows = [], []
    if batch:
        feats.append(embed_batch(model, batch)); rows.extend(batch_rows)
    X = np.vstack(feats) if feats else np.zeros((0, 1536), np.float32)
    return X, rows


def build_split_features(df, model, augment_minority=False, label_col="poisonous", name=""):
    ids = df["uuid_image"].astype(str).tolist()
    labels = df[label_col].astype(int).values
    paths = [resolve_image_path(u, IMAGES_DIR) for u in ids]
    missing = [u for u, p in zip(ids, paths) if p is None]
    if missing:
        print(f"[WARN] {len(missing)} missing images in {name} split.")
    print(f"Class distribution: {Counter(labels)}")

    X_parts, id_parts, y_parts = [], [], []
    for cls in (0, 1):
        idx = np.where(labels == cls)[0]
        if len(idx) == 0:
            continue
        aug_times = 1
        if augment_minority:
            majority = max((labels == 0).sum(), (labels == 1).sum())
            if len(idx) < majority:
                aug_times = min(MAX_AUG_TIMES, math.ceil(majority / len(idx)))
                print(f"[INFO] Augmenting class {cls}: {len(idx)} images x{aug_times}")
        X, rows = extract(model, [paths[j] for j in idx], aug_times, desc=f"{name} class {cls}")
        X_parts.append(X)
        id_parts += [ids[idx[r]] for r in rows]
        y_parts.append(np.full(len(rows), cls, dtype=int))

    return np.vstack(X_parts), id_parts, np.concatenate(y_parts), missing


# -------------------- MAIN --------------------
def main():
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Device:", DEVICE)
    model = load_backbone()

    for name, csv, aug in [("train", TRAIN_CSV, True), ("val", VAL_CSV, False), ("test", TEST_CSV, False)]:
        print(f"\n--- {name.upper()} split ---")
        df = pd.read_csv(csv)
        X, ids, y, _ = build_split_features(df, model, augment_minority=aug, name=name)
        print(f"{name} features: {X.shape}")
        joblib.dump({"X": X, "ids": ids, "y": y},
                    os.path.join(OUT_DIR, f"features_cnn_{name}.pkl"), compress=3)

    print(f"\nAll features saved to: {OUT_DIR}")
    print(f"Elapsed: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
