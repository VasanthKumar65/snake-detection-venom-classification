"""
check_augmentation_balance.py
Verifies data augmentation and class balancing
used in extract_cnn_features_cpu.py
"""

import os
import pandas as pd
import joblib
from collections import Counter
import matplotlib.pyplot as plt
import albumentations as A
import cv2

# ---------------- CONFIG ----------------
BASE_DIR = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project"
CSV_PATHS = {
    "Train": os.path.join(BASE_DIR, "train_split.csv"),
    "Val":   os.path.join(BASE_DIR, "val_split.csv"),
    "Test":  os.path.join(BASE_DIR, "test_split.csv"),
}

FEATURE_PATH = os.path.join(BASE_DIR, "cnn_features", "features_cnn_train.pkl")
IMAGES_DIR = os.path.join(BASE_DIR, "Images")

# -------------------------------------------------
# 1️⃣ Check class distribution in CSVs
# -------------------------------------------------
print("\n=== CLASS DISTRIBUTION BEFORE AUGMENTATION (From CSVs) ===")
for name, path in CSV_PATHS.items():
    df = pd.read_csv(path)
    counts = Counter(df["poisonous"])
    print(f"{name} split -> {counts}")

# -------------------------------------------------
# 2️⃣ Check feature-level class balance (after augmentation)
# -------------------------------------------------
if os.path.exists(FEATURE_PATH):
    print("\n=== CLASS DISTRIBUTION AFTER AUGMENTATION (From extracted features) ===")
    train_feats = joblib.load(FEATURE_PATH)
    y = train_feats["y"]
    counts = Counter(y)
    print(f"Train features -> {counts}")
    print(f"Feature array shape: {train_feats['X'].shape}")
else:
    print("\n[WARN] features_cnn_train.pkl not found. Run 09_extract_cnn_features_cpu.py first!")

# -------------------------------------------------
# 3️⃣ OPTIONAL: Visualize example augmentations
# -------------------------------------------------
print("\nShowing augmentation examples (close the image window to continue)...")

augmenter = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.15),
    A.RandomRotate90(p=0.3),
    A.Rotate(limit=25, p=0.4),
    A.RandomResizedCrop(size=(300, 300), scale=(0.8, 1.0), p=0.45),
    A.ColorJitter(p=0.4),
    A.MotionBlur(blur_limit=3, p=0.1),
    A.GaussNoise(var_limit=(5.0, 30.0), p=0.1),
], p=1.0)

# Replace this with a known venomous example image filename from your dataset
EXAMPLE_IMG = os.path.join(IMAGES_DIR, "example_venomous_snake.jpg")

if not os.path.exists(EXAMPLE_IMG):
    print(f"[WARN] Example image not found at {EXAMPLE_IMG}. Update EXAMPLE_IMG path manually.")
else:
    img = cv2.cvtColor(cv2.imread(EXAMPLE_IMG), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(15,4))
    plt.suptitle("Augmentation Samples for One Venomous Image", fontsize=14)
    for i in range(5):
        aug_img = augmenter(image=img)["image"]
        plt.subplot(1,5,i+1)
        plt.imshow(aug_img)
        plt.axis('off')
    plt.show()

print("\n✅ Verification complete.")
