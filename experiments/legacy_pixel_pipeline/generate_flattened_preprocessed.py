import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

# ==========================================================
# 1. Configuration
# ==========================================================
IMG_SIZE = (128, 128)  # You can adjust based on your preprocess step
OUTPUT_FILE = "flattened_preprocessed.pkl"

# ==========================================================
# 2. Load CSVs
# ==========================================================
print("Loading train/val/test CSVs...")

train_df = pd.read_csv("train_split.csv")
val_df = pd.read_csv("val_split.csv")
test_df = pd.read_csv("test_split.csv")

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# ==========================================================
# 3. Combine all image paths
# ==========================================================
all_paths = (
    train_df["real_image_path"].tolist()
    + val_df["real_image_path"].tolist()
    + test_df["real_image_path"].tolist()
)

print(f"Total images to process: {len(all_paths)}")

# ==========================================================
# 4. Define helper function to load & flatten image
# ==========================================================
def load_and_flatten(path):
    try:
        img = Image.open(path).convert("RGB")
        img = img.resize(IMG_SIZE)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # normalize
        return arr.flatten()
    except Exception as e:
        print(f"⚠️ Error loading {path}: {e}")
        # return an empty array if failure (same size as valid one)
        return np.zeros(IMG_SIZE[0] * IMG_SIZE[1] * 3, dtype=np.float32)

# ==========================================================
# 5. Load and flatten all images
# ==========================================================
print("Loading and flattening all images (this may take a while)...")
all_flat = []

for path in tqdm(all_paths, desc="Flattening images"):
    flat = load_and_flatten(path)
    all_flat.append(flat)

all_flat = np.stack(all_flat)
print(f"✅ Done! Final shape: {all_flat.shape}")

# ==========================================================
# 6. Save to pickle
# ==========================================================
with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(all_flat, f)

print(f"✅ Saved flattened preprocessed images → {OUTPUT_FILE}")
