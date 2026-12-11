import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
import joblib

# === CONFIG ===
CSV_PATH = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\snake_dataset_clean.csv"
OUTPUT_FEATURES = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\features_resized_normalized.pkl"

# Image settings
IMG_SIZE = (128, 128)  # Resize all images to 128x128 (good tradeoff: detail vs. speed)

# Load clean dataset
df = pd.read_csv(CSV_PATH)

print(f"🔍 Processing {len(df)} images...")

features = []
image_ids = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing images"):
    img_path = row["real_image_path"]

    # Read image
    img = cv2.imread(img_path)
    if img is None:
        continue

    # Resize
    img_resized = cv2.resize(img, IMG_SIZE)

    # Normalize (scale pixel values to 0–1)
    img_normalized = img_resized.astype("float32") / 255.0

    # Flatten into 1D vector (128x128x3 = 49,152 features)
    img_flat = img_normalized.flatten()

    # Store features + id
    features.append(img_flat)
    image_ids.append(row["uuid_image"])

# Convert to numpy array
X = np.array(features)

print(f"✅ Preprocessing complete! Shape of feature matrix: {X.shape}")

# Save features + ids
joblib.dump({"X": X, "ids": image_ids}, OUTPUT_FEATURES)
print(f"💾 Features saved to {OUTPUT_FEATURES}")
